#!/usr/bin/env python3
"""Cross-Architecture Shared Latent Tug Spectral Audit (27B–30B Frontier + 1.7B + Untrained Null).

Measures sink-free centered Orthogonal Procrustes / Fit-Wide GPA alignment across heterogeneous
open-weight language models over Modes 1..512 (including mid-rank Modes 65..288, hard-sliced
per-donor bands, Fit-Wide pull-up, and 2-vs-2 split-half reliability).

Usage:
  python3 scripts/analyze_cross_model_tug.py --out-json results/frontier_30b_spectral_results.json --purge-hf-cache
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.modules["kernels"] = None

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.utils import logging as tlog

from stage0_graft.anchors import get_tagged_anchors
from stage0_graft.compiler import LFM3TokenizerWrap, align_token_positions, purge_hf_cache, run_forward_get_hs
from stage0_graft.procrustes import compress_to_top_pca, fit_gpa_and_eval

tlog.set_verbosity_error()

AUDIT_MODELS = [
    {"key": "lfm3_17b",     "hf": "LiquidAI/LFM3-1.7B-Base",                "family": "ShortConv+SWA+Attn 1.7B"},
    {"key": "qwen38_27b",   "hf": "Qwen/Qwen3.8-27B",                       "family": "GatedDeltaNet+RoPE 27B"},
    {"key": "muse_30b",     "hf": "meta-models/Muse-Glimmer-1.5-30B",       "family": "Muse-Glimmer-1.5 30B"},
    {"key": "cascade3_30b", "hf": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "family": "Mamba2+MoE Hybrid 30B-A3B"},
    {"key": "gemma4_26b",   "hf": "google/gemma-4-26B-A4B-it",              "family": "SWA+Global+PLE MoE 26B-A4B"},
]
MAX_PCA_MODES = 512


def capture_model_pca(
    spec: dict,
    anchor_texts: list[str],
    ttok: LFM3TokenizerWrap,
    fit_sf: np.ndarray,
    n_grid: int,
    cache_dir: Path,
    purge_cache: bool,
) -> dict | None:
    key = spec["key"]
    cpath = cache_dir / f"f30b_{key}_g{n_grid}_a{len(anchor_texts)}.npz"
    if cpath.exists():
        print(f"  [{key:14s}] Loaded cached top-512 PCA -> {cpath.name}", flush=True)
        with np.load(cpath) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "evals": z["evals"].astype(np.float32),
                "lg_cos": float(z["lg_cos"]),
                "d_model": int(z["d_model"]),
                "n_layers_raw": int(z["n_layers_raw"]),
            }

    t0 = time.time()
    repo = spec["hf"]
    print(f"  [{key:14s}] Loading {repo} ({spec['family']})...", flush=True)
    dtok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=False)
    arch_str = " ".join(getattr(cfg, "architectures", None) or [])
    load_kw = dict(dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False, low_cpu_mem_usage=True)
    cls = AutoModelForImageTextToText if ("ConditionalGeneration" in arch_str or "ImageTextToText" in arch_str) else AutoModelForCausalLM
    try:
        model = cls.from_pretrained(repo, use_kernels=False, **load_kw)
    except TypeError:
        model = cls.from_pretrained(repo, **load_kw)

    for attr in ("vision_tower", "visual", "vision_model", "audio_tower", "multi_modal_projector"):
        for obj in (model, getattr(model, "model", None)):
            if obj is not None and hasattr(obj, attr):
                try:
                    delattr(obj, attr)
                except Exception:
                    pass
    torch.cuda.empty_cache()
    model.eval()

    try:
        first_dev = next(model.parameters()).device
        out_emb = model.get_output_embeddings()
        head_w = (out_emb.weight if out_emb is not None else model.get_input_embeddings().weight).detach().float().cpu().numpy()

        probe_ids = dtok.encode(anchor_texts[0], add_special_tokens=False)[:24]
        t_pr = torch.tensor([probe_ids], dtype=torch.long, device=first_dev)
        lg_p, hs_p = run_forward_get_hs(model, t_pr, torch.ones_like(t_pr))
        h_last = hs_p[-1][0].float().cpu().numpy()
        lg_true = lg_p[0].float().cpu().numpy()
        n_L, d_m = len(hs_p) - 1, int(h_last.shape[-1])
        lg_raw = h_last @ head_w[: lg_true.shape[-1]].T
        lg_tc = lg_true - lg_true.mean(axis=1, keepdims=True)
        lg_rc = lg_raw - lg_raw.mean(axis=1, keepdims=True)
        sc = float(np.sum(lg_rc * lg_tc) / (np.sum(lg_rc ** 2) + 1e-12))
        lg_cos = float(np.sum((lg_rc * sc) * lg_tc) / (np.linalg.norm(lg_rc * sc) * np.linalg.norm(lg_tc) + 1e-12))
        del lg_p, hs_p, head_w
        torch.cuda.empty_cache()

        mapped = [align_token_positions(ttok, dtok, txt) for txt in anchor_texts]
        pad_id = dtok.pad_token_id if dtok.pad_token_id is not None else (dtok.eos_token_id or 0)
        order = sorted(range(len(anchor_texts)), key=lambda i: len(mapped[i][1]))
        H_per_anc = [[None] * len(anchor_texts) for _ in range(n_grid + 1)]

        for bi in range(0, len(order), 2):
            idxs = order[bi : bi + 2]
            max_len = max(len(mapped[i][1]) for i in idxs)
            inp = np.full((len(idxs), max_len), pad_id, dtype=np.int64)
            attn_m = np.zeros((len(idxs), max_len), dtype=np.int64)
            for r, i in enumerate(idxs):
                d_ids = mapped[i][1]
                inp[r, : len(d_ids)] = d_ids
                attn_m[r, : len(d_ids)] = 1
            _, hs_t = run_forward_get_hs(model, torch.tensor(inp, device=first_dev), torch.tensor(attn_m, device=first_dev))
            hs_grid = []
            for s in range(n_grid + 1):
                f = s * n_L / float(n_grid)
                l0, l1 = int(math.floor(f)), min(n_L, int(math.floor(f)) + 1)
                a = f - l0
                if s == n_grid or l0 == l1:
                    hs_grid.append(hs_t[l1 if s == n_grid else l0].detach().float().cpu().numpy())
                else:
                    hs_grid.append(((1.0 - a) * hs_t[l0].detach().float() + a * hs_t[l1].detach().float()).cpu().numpy())
            del hs_t
            for r, i in enumerate(idxs):
                m_map = np.array(mapped[i][2], dtype=np.int64)
                for s in range(n_grid + 1):
                    H_per_anc[s][i] = hs_grid[s][r, m_map]
            del hs_grid

        H_cat = [np.concatenate(H_per_anc[s], axis=0).astype(np.float32) for s in range(n_grid + 1)]
        del H_per_anc, model
        gc.collect()
        torch.cuda.empty_cache()

        comp = compress_to_top_pca(H_cat, fit_sf, MAX_PCA_MODES)
        del H_cat
        save_d = {
            "evals": comp["evals"],
            "lg_cos": np.array(lg_cos, dtype=np.float32),
            "d_model": np.array(d_m, dtype=np.int32),
            "n_layers_raw": np.array(n_L, dtype=np.int32),
        }
        for s in range(n_grid + 1):
            save_d[f"Z_{s}"] = comp["Z_pca"][s]
        np.savez(cpath, **save_d)
        print(f"  [{key:14s}] OK ({n_L}L d={d_m}, lg_cos={lg_cos:.5f}, {time.time() - t0:.1f}s)", flush=True)
        return {
            "Z_pca": [z.astype(np.float32) for z in comp["Z_pca"]],
            "evals": comp["evals"],
            "lg_cos": lg_cos,
            "d_model": d_m,
            "n_layers_raw": n_L,
        }
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        if purge_cache:
            purge_hf_cache(repo)


def capture_rand_null(t_ids_list: list[list[int]], fit_sf: np.ndarray, n_grid: int, cache_dir: Path) -> dict:
    cpath = cache_dir / f"f30b_rand_null_g{n_grid}_a{len(t_ids_list)}.npz"
    if cpath.exists():
        with np.load(cpath) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "evals": z["evals"].astype(np.float32),
                "lg_cos": 1.0,
                "d_model": 2048,
                "n_layers_raw": 24,
            }
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LlamaConfig(
        vocab_size=128000, hidden_size=2048, intermediate_size=5632,
        num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=4, max_position_embeddings=2048,
    )
    model = LlamaForCausalLM(cfg).to(dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32).eval()
    H_per_anc = [[None] * len(t_ids_list) for _ in range(n_grid + 1)]
    order = sorted(range(len(t_ids_list)), key=lambda i: len(t_ids_list[i]))
    for bi in range(0, len(order), 8):
        idxs = order[bi : bi + 8]
        max_len = max(len(t_ids_list[i]) for i in idxs)
        inp = np.zeros((len(idxs), max_len), dtype=np.int64)
        am = np.zeros((len(idxs), max_len), dtype=np.int64)
        for r, i in enumerate(idxs):
            L = len(t_ids_list[i])
            inp[r, :L] = t_ids_list[i]
            am[r, :L] = 1
        with torch.no_grad():
            out = model(input_ids=torch.tensor(inp, device=dev), attention_mask=torch.tensor(am, device=dev), output_hidden_states=True, use_cache=False)
        hs_t = out.hidden_states
        n_L = len(hs_t) - 1
        for s in range(n_grid + 1):
            f = s * n_L / float(n_grid)
            l0, l1 = int(math.floor(f)), min(n_L, int(math.floor(f)) + 1)
            a = f - l0
            h_s = (hs_t[l1 if s == n_grid else l0] if (s == n_grid or l0 == l1) else ((1 - a) * hs_t[l0] + a * hs_t[l1])).detach().float().cpu().numpy()
            for r, i in enumerate(idxs):
                H_per_anc[s][i] = h_s[r, : len(t_ids_list[i])]
    H_cat = [np.concatenate(H_per_anc[s], axis=0).astype(np.float32) for s in range(n_grid + 1)]
    del model, H_per_anc
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    comp = compress_to_top_pca(H_cat, fit_sf, MAX_PCA_MODES)
    save_d = {"evals": comp["evals"], "lg_cos": np.array(1.0, dtype=np.float32), "d_model": np.array(2048, dtype=np.int32), "n_layers_raw": np.array(24, dtype=np.int32)}
    for s in range(n_grid + 1):
        save_d[f"Z_{s}"] = comp["Z_pca"][s]
    np.savez(cpath, **save_d)
    return {"Z_pca": [z.astype(np.float32) for z in comp["Z_pca"]], "evals": comp["evals"], "lg_cos": 1.0, "d_model": 2048, "n_layers_raw": 24}


def main():
    ap = argparse.ArgumentParser(description="Sink-free centered Orthogonal Procrustes cross-model tug audit.")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/stage0_spectral_cache"))
    ap.add_argument("--n-grid", type=int, default=12)
    ap.add_argument("--purge-hf-cache", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("results/frontier_30b_spectral_results.json"))
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    tagged = get_tagged_anchors()
    tags = [t for t, _ in tagged]
    texts = [x for _, x in tagged]
    ttok = LFM3TokenizerWrap(args.cache_dir)
    t_ids_list = [ttok.encode(x) for x in texts]

    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate([np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))])
    val_mask = ~fit_mask
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    tag_per_tok = np.concatenate([np.full(len(t_ids_list[i]), tags[i]) for i in range(len(t_ids_list))])
    fit_sf, val_sf = fit_mask & sink_free, val_mask & sink_free

    data, meta = {}, []
    for sp in AUDIT_MODELS:
        res = capture_model_pca(sp, texts, ttok, fit_sf, args.n_grid, args.cache_dir, args.purge_hf_cache)
        if res is not None:
            data[sp["key"]] = res
            meta.append({"key": sp["key"], "hf": sp["hf"], "family": sp["family"], "d_model": res["d_model"], "n_layers_raw": res["n_layers_raw"], "lg_cos": round(res["lg_cos"], 5)})
    data["rand_null"] = capture_rand_null(t_ids_list, fit_sf, args.n_grid, args.cache_dir)

    loaded_all = [sp["key"] for sp in AUDIT_MODELS if sp["key"] in data]
    giants_only = [k for k in loaded_all if k != "lfm3_17b"]
    results = {"meta": meta, "loaded_all": loaded_all, "giants_only": giants_only}

    for pool_name, pool_keys in [("giants_only", giants_only), ("all_with_lfm3_17b", loaded_all)]:
        if len(pool_keys) < 2:
            continue
        rank_sweep = {}
        for R in (64, 128, 160, 192, 224, 256, 288, 384):
            ev_fn, _ = fit_gpa_and_eval(pool_keys, data, fit_sf, val_sf, tag_per_tok, args.n_grid, 0, R)
            rank_sweep[str(R)] = {
                "full": ev_fn(0, R),
                "core_1_64": ev_fn(0, 64)["mean_cos"],
                "core_1_128": ev_fn(0, 128)["mean_cos"] if R >= 128 else None,
            }
        ev512, _ = fit_gpa_and_eval(pool_keys, data, fit_sf, val_sf, tag_per_tok, args.n_grid, 0, 512)
        global_bands = {
            name: ev512(slo, shi)
            for name, slo, shi in [
                ("Modes 1..16 (16)", 0, 16), ("Modes 17..64 (48)", 16, 64), ("Modes 1..64 (64)", 0, 64),
                ("Modes 65..128 (64)", 64, 128), ("Modes 129..192 (64)", 128, 192), ("Modes 193..224 (32)", 192, 224),
                ("Modes 225..288 (64)", 224, 288), ("Modes 65..288 (224)", 64, 288),
                ("Modes 289..384 (96)", 288, 384), ("Modes 385..512 (128)", 384, 512),
            ]
        }
        hard_bands = {}
        for name, slo, shi in [
            ("Hard 1..64 (64)", 0, 64), ("Hard 65..288 (224)", 64, 288),
            ("Hard 289..384 (96)", 288, 384), ("Hard 385..512 (128)", 384, 512),
        ]:
            evh, _ = fit_gpa_and_eval(pool_keys, data, fit_sf, val_sf, tag_per_tok, args.n_grid, slo, shi)
            hm = evh(0, shi - slo)
            hm["var_frac_pct"] = round(float(np.mean([data[mk]["evals"][slo:shi].sum() / data[mk]["evals"].sum() * 100.0 for mk in pool_keys])), 2)
            hard_bands[name] = hm
        results[pool_name] = {"rank_sweep": rank_sweep, "global_bands_r512": global_bands, "hard_bands": hard_bands}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved cross-model spectral report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
