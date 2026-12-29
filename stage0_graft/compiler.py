"""Closed-form Step-0 Spectral Graft Compiler.

Captures multi-donor hidden trajectories on a balanced anchor set, solves a Fit-Wide
Generalized Procrustes consensus frame, and compiles all target weights (`tok_emb`,
GQA attention `wq`/`wkv`/`wo`, prototype-seeded SwiGLU `gate`/`up`/`down`, `norm_final`,
and ridge-calibrated `lm_head`) in closed form with a constant ballast rail `B0 = sqrt(d)`.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .model import MSA2Config, MSA2LM, PRESETS, apply_partial_rope, init_weights, rope_tables
from .procrustes import rms_np

FRONTIER_DONORS_4 = [
    {"key": "lfm3_17b",     "hf": "LiquidAI/LFM3-1.7B-Base",                "family": "ShortConv+SWA+Attn 1.7B"},
    {"key": "qwen38_27b",   "hf": "Qwen/Qwen3.8-27B",                       "family": "GatedDeltaNet+RoPE 27B"},
    {"key": "muse_30b",     "hf": "meta-models/Muse-Glimmer-1.5-30B",       "family": "Muse-Glimmer-1.5 30B"},
    {"key": "cascade3_30b", "hf": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "family": "Mamba2+MoE Hybrid 30B-A3B"},
]

LFM3_VOCAB_PAD = 128000
LFM3_BOS_ID    = 124894  # <|startoftext|>
LFM3_EOT_ID    = 124895  # <|endoftext|>
LFM3_IM_START  = 124899  # <|im_start|>
LFM3_IM_END    = 124900  # <|im_end|>
LFM3_THINK_S   = 124901  # <think>
LFM3_THINK_E   = 124902  # </think>

MSA2_1B_LFM3_CFG = PRESETS["1b_lfm3"]


class LFM3TokenizerWrap:
    """Thin wrapper around the LiquidAI/LFM3-1.7B 128K multilingual tokenizer."""

    def __init__(self, cache_dir: Path):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        local_p = cache_dir / "lfm3_tokenizer.json"
        if not local_p.exists():
            p = hf_hub_download("LiquidAI/LFM3-1.7B-Base", "tokenizer.json")
            shutil.copy2(p, local_p)
        self.tok = Tokenizer.from_file(str(local_p))
        self.active_vocab = self.tok.get_vocab_size()
        self.pad_vocab = LFM3_VOCAB_PAD

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode_single_strings(self) -> List[str]:
        return [self.tok.decode([i], skip_special_tokens=False) for i in range(self.active_vocab)]


def purge_hf_cache(repo_id: str) -> None:
    """Remove downloaded Hugging Face hub/xet blobs between large 30B donor captures."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    for sub in ("hub", "xet"):
        p = hf_home / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    print(f"    [disk-safe] Purged HF hub/xet cache ({hf_home}) after {repo_id}", flush=True)


def align_token_positions(ttok: LFM3TokenizerWrap, dtok, text: str) -> Tuple[List[int], List[int], List[int]]:
    """Map every target-tokenizer span end to the closest donor-tokenizer character offset."""
    enc_t = ttok.tok.encode(text, add_special_tokens=False)
    t_ids = enc_t.ids
    t_ends = [off[1] for off in enc_t.offsets]

    d_ids = dtok.encode(text, add_special_tokens=False)
    if not d_ids:
        return t_ids, [0], [0] * len(t_ids)
    d_ends = None
    try:
        enc_d = dtok(text, add_special_tokens=False, return_offsets_mapping=True)
        if "offset_mapping" in enc_d and len(enc_d["offset_mapping"]) == len(d_ids):
            d_ends = [o[1] for o in enc_d["offset_mapping"]]
    except Exception:
        pass
    if d_ends is None:
        d_ends = [len(dtok.decode(d_ids[: k + 1], skip_special_tokens=False)) for k in range(len(d_ids))]
    d_ends_arr = np.array(d_ends, dtype=np.int64)
    pos_map = [int(np.argmin(np.abs(d_ends_arr - te))) for te in t_ends]
    return t_ids, d_ids, pos_map


def map_vocab_to_donor(
    ttok: LFM3TokenizerWrap,
    tok_strings: Sequence[str],
    dtok,
    emb_w: np.ndarray,
    head_w: np.ndarray,
    is_lfm3_exact: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map all target vocabulary slots into a donor's input embedding and readout matrices."""
    V_pad = ttok.pad_vocab
    V_act = ttok.active_vocab
    d_m = emb_w.shape[1]
    V_d = emb_w.shape[0]
    emb_out = np.zeros((V_pad, d_m), dtype=np.float32)
    head_out = np.zeros((V_pad, d_m), dtype=np.float32)

    if is_lfm3_exact:
        n_copy = min(V_pad, V_d)
        emb_out[:n_copy] = emb_w[:n_copy]
        head_out[:n_copy] = head_w[:n_copy]
        return emb_out, head_out

    special_map = {}
    eos_d = dtok.eos_token_id if dtok.eos_token_id is not None else 0
    bos_d = dtok.bos_token_id if dtok.bos_token_id is not None else eos_d
    special_map[LFM3_BOS_ID] = bos_d
    special_map[LFM3_EOT_ID] = eos_d
    special_map[LFM3_IM_END] = eos_d
    for tid, s_tok in [(LFM3_IM_START, "<|im_start|>"), (LFM3_THINK_S, "<think>"), (LFM3_THINK_E, "</think>")]:
        cand = dtok.convert_tokens_to_ids(s_tok)
        if isinstance(cand, int) and 0 <= cand < V_d and cand != dtok.unk_token_id:
            special_map[tid] = cand

    CHUNK = 16384
    all_ids: List[List[int]] = []
    for st in range(0, V_act, CHUNK):
        batch = list(tok_strings[st : st + CHUNK])
        enc = dtok(batch, add_special_tokens=False)["input_ids"]
        all_ids.extend(enc)

    for gid in range(V_act):
        if gid in special_map:
            did = special_map[gid]
            emb_out[gid] = emb_w[did]
            head_out[gid] = head_w[did]
            continue
        ids = [i for i in all_ids[gid] if 0 <= i < V_d]
        if len(ids) == 1:
            emb_out[gid] = emb_w[ids[0]]
            head_out[gid] = head_w[ids[0]]
        elif len(ids) > 1:
            emb_out[gid] = emb_w[ids].mean(axis=0)
            head_out[gid] = 0.85 * head_w[ids].mean(axis=0)
        else:
            emb_out[gid] = emb_w[0]
            head_out[gid] = 0.0

    return emb_out, head_out


def run_forward_get_hs(model, t_in: torch.Tensor, t_am: torch.Tensor):
    """Extract `(logits, hidden_states)` robustly across CausalLM and multimodal wrapper classes."""
    with torch.no_grad():
        try:
            out = model(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
        except Exception:
            lm = getattr(model, "language_model", None) or getattr(getattr(model, "model", None), "language_model", None)
            if lm is not None:
                out = lm(input_ids=t_in, attention_mask=t_am, output_hidden_states=True, use_cache=False)
            else:
                out = model(input_ids=t_in, output_hidden_states=True, use_cache=False)
    hs = getattr(out, "hidden_states", None)
    if hs is None:
        hs = getattr(out, "decoder_hidden_states", None)
    return out.logits, list(hs)


def capture_frontier_donor(
    spec: dict,
    anchor_texts: Sequence[str],
    ttok: LFM3TokenizerWrap,
    tok_strings: Sequence[str],
    fit_sf: np.ndarray,
    fit_mask: np.ndarray,
    n_grid: int,
    r_fit: int,
    cache_dir: Path,
    purge_cache: bool,
) -> dict:
    """Run BF16 forward passes on a Hugging Face donor and compress immediately into top-`r_fit`
    standardized PCA trajectories, projected input embeddings, and final-layer SVD readout factors."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    key = spec["key"]
    cpath = cache_dir / f"compile_f30b_{key}_g{n_grid}_r{r_fit}_a{len(anchor_texts)}.npz"
    if cpath.exists():
        print(f"  [{key:14s}] Loaded cached compile bundle -> {cpath.name}", flush=True)
        with np.load(cpath) as z:
            return {
                "Z_pca": [z[f"Z_{s}"].astype(np.float32) for s in range(n_grid + 1)],
                "emb_pca": z["emb_pca"].astype(np.float32),
                "H_last_svd_u": z["H_last_svd_u"].astype(np.float32),
                "head_last_svd": z["head_last_svd"].astype(np.float32),
                "lg_cos": float(z["lg_cos"]),
                "d_model": int(z["d_model"]),
                "n_layers_raw": int(z["n_layers_raw"]),
            }

    t0 = time.time()
    repo = spec["hf"]
    print(f"  [{key:14s}] Loading {repo} ({spec['family']}) in BF16...", flush=True)
    dtok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=False)
    arch_str = " ".join(getattr(cfg, "architectures", None) or [])
    load_kw = dict(dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False, low_cpu_mem_usage=True)
    if "ConditionalGeneration" in arch_str or "ImageTextToText" in arch_str:
        try:
            model = AutoModelForImageTextToText.from_pretrained(repo, use_kernels=False, **load_kw)
        except TypeError:
            model = AutoModelForImageTextToText.from_pretrained(repo, **load_kw)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, use_kernels=False, **load_kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(repo, **load_kw)

    for attr in ("vision_tower", "visual", "vision_model", "audio_tower", "multi_modal_projector"):
        for obj in (model, getattr(model, "model", None)):
            if obj is not None and hasattr(obj, attr):
                try:
                    delattr(obj, attr)
                except Exception:
                    pass
    torch.cuda.empty_cache()
    model.eval()
    first_dev = next(model.parameters()).device
    print(f"  [{key:14s}] Loaded in {time.time() - t0:.1f}s (VRAM={torch.cuda.memory_allocated() / 1e9:.1f}GB)", flush=True)

    try:
        emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        out_emb = model.get_output_embeddings()
        head_w = (out_emb.weight if out_emb is not None else model.get_input_embeddings().weight).detach().float().cpu().numpy()

        # Least-squares logit scale calibration
        probe_ids = dtok.encode(anchor_texts[0], add_special_tokens=False)[:24]
        t_pr = torch.tensor([probe_ids], dtype=torch.long, device=first_dev)
        lg_p, hs_p = run_forward_get_hs(model, t_pr, torch.ones_like(t_pr))
        h_last_p = hs_p[-1][0].float().cpu().numpy()
        lg_true = lg_p[0].float().cpu().numpy()
        n_L = len(hs_p) - 1
        d_m = int(h_last_p.shape[-1])
        lg_raw = h_last_p @ head_w[: lg_true.shape[-1]].T
        lg_tc = lg_true - lg_true.mean(axis=1, keepdims=True)
        lg_rc = lg_raw - lg_raw.mean(axis=1, keepdims=True)
        lg_scale = float(np.sum(lg_rc * lg_tc) / (np.sum(lg_rc ** 2) + 1e-12))
        lg_cos = float(np.sum((lg_rc * lg_scale) * lg_tc) / (np.linalg.norm(lg_rc * lg_scale) * np.linalg.norm(lg_tc) + 1e-12))
        head_w = head_w * lg_scale
        del lg_p, hs_p
        torch.cuda.empty_cache()

        emb_lfm3, head_lfm3 = map_vocab_to_donor(
            ttok, tok_strings, dtok, emb_w, head_w, is_lfm3_exact=(key == "lfm3_17b")
        )
        del emb_w, head_w

        mapped = [align_token_positions(ttok, dtok, txt) for txt in anchor_texts]
        pad_id = dtok.pad_token_id if dtok.pad_token_id is not None else (dtok.eos_token_id or 0)
        order = sorted(range(len(anchor_texts)), key=lambda i: len(mapped[i][1]))
        H_per_anc: List[List[np.ndarray | None]] = [[None] * len(anchor_texts) for _ in range(n_grid + 1)]

        B_CAP = 4 if d_m <= 2688 else 2
        t_fwd = time.time()
        for bi in range(0, len(order), B_CAP):
            idxs = order[bi : bi + B_CAP]
            max_len = max(len(mapped[i][1]) for i in idxs)
            inp = np.full((len(idxs), max_len), pad_id, dtype=np.int64)
            attn_m = np.zeros((len(idxs), max_len), dtype=np.int64)
            for r, i in enumerate(idxs):
                d_ids = mapped[i][1]
                inp[r, : len(d_ids)] = d_ids
                attn_m[r, : len(d_ids)] = 1
            t_in = torch.tensor(inp, dtype=torch.long, device=first_dev)
            t_am = torch.tensor(attn_m, dtype=torch.long, device=first_dev)
            _, hs_t = run_forward_get_hs(model, t_in, t_am)
            hs_grid = []
            for s in range(n_grid + 1):
                f = s * n_L / float(n_grid)
                l0 = int(math.floor(f))
                l1 = min(n_L, l0 + 1)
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

        # Standardize across n_grid + 1 depths and compute top-r_fit PCA
        sub_idx = np.where(fit_sf)[0][::2]
        H_std_all, blocks = [], []
        for s in range(n_grid + 1):
            X = H_cat[s]
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
            mu = Xn[fit_sf].mean(axis=0, keepdims=True)
            Xc = Xn - mu
            rms = float(np.sqrt(np.mean(np.sum(Xc[fit_sf] ** 2, axis=1)))) + 1e-8
            H_std = (Xc / rms).astype(np.float32)
            H_std_all.append(H_std)
            blocks.append(H_std[sub_idx])
        S = np.concatenate(blocks, axis=0)
        St = torch.from_numpy(S).to("cuda", dtype=torch.float32)
        cov_t = (St.T @ St) / float(S.shape[0])
        _, evecs_t = torch.linalg.eigh(cov_t.double())
        V_K = evecs_t.cpu().numpy()[:, ::-1][:, :r_fit].astype(np.float32)
        del St, cov_t, evecs_t
        torch.cuda.empty_cache()

        Z_pca = [np.matmul(H_std_all[s], V_K).astype(np.float16) for s in range(n_grid + 1)]
        En = emb_lfm3 / (np.linalg.norm(emb_lfm3, axis=1, keepdims=True) + 1e-8)
        emb_pca = np.matmul(En, V_K).astype(np.float16)
        del emb_lfm3, En, H_std_all, blocks, S

        # Final-layer SVD factorization for compact ensemble readout regression
        K_lg = min(r_fit, d_m)
        H_last = H_cat[n_grid]
        Hlt = torch.from_numpy(H_last).to("cuda", dtype=torch.float32)
        cov_l = (Hlt[fit_mask].T @ Hlt[fit_mask]) / float(fit_mask.sum())
        _, el_t = torch.linalg.eigh(cov_l.double())
        V_last = el_t[:, -K_lg:].flip(1).float()
        H_last_svd_u = (Hlt @ V_last).cpu().numpy().astype(np.float16)
        head_last_svd = np.empty((head_lfm3.shape[0], K_lg), dtype=np.float16)
        for st in range(0, head_lfm3.shape[0], 16384):
            ht = torch.from_numpy(head_lfm3[st : st + 16384]).to("cuda", dtype=torch.float32)
            head_last_svd[st : st + 16384] = (ht @ V_last).cpu().numpy().astype(np.float16)
        del Hlt, cov_l, el_t, V_last, head_lfm3, H_cat
        gc.collect()
        torch.cuda.empty_cache()

        save_d = {
            "emb_pca": emb_pca,
            "H_last_svd_u": H_last_svd_u,
            "head_last_svd": head_last_svd,
            "lg_cos": np.array(lg_cos, dtype=np.float32),
            "d_model": np.array(d_m, dtype=np.int32),
            "n_layers_raw": np.array(n_L, dtype=np.int32),
        }
        for s in range(n_grid + 1):
            save_d[f"Z_{s}"] = Z_pca[s]
        np.savez(cpath, **save_d)
        print(
            f"  [{key:14s}] OK: {n_L}L d={d_m} lg_cos={lg_cos:.5f} fwd={time.time() - t_fwd:.1f}s total={time.time() - t0:.1f}s",
            flush=True,
        )
        return {
            "Z_pca": [z.astype(np.float32) for z in Z_pca],
            "emb_pca": emb_pca.astype(np.float32),
            "H_last_svd_u": H_last_svd_u.astype(np.float32),
            "head_last_svd": head_last_svd.astype(np.float32),
            "lg_cos": lg_cos,
            "d_model": d_m,
            "n_layers_raw": n_L,
        }
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        if purge_cache:
            purge_hf_cache(repo)


def compile_stage0_model(
    cfg: MSA2Config,
    cons: dict,
    t_ids_list: Sequence[Sequence[int]],
    rank: int,
    device: torch.device,
    dial_emb_std: float = 0.05,
    seed: int = 2026,
) -> Tuple[MSA2LM, List[dict]]:
    """Compile Fit-Wide Rank-`rank` consensus geometry into a freshly initialized `MSA2LM`
    in closed form with an exact ballast rail (`B0 = sqrt(d_model)`) at column `d_model - 1`."""
    d_m, d_h, d_R, H_q, H_kv = cfg.d_model, cfg.d_head, cfg.d_rotary, cfg.n_heads, cfg.n_kv_heads
    d_v = d_h - d_R
    assert rank <= H_kv * d_v, f"Rank {rank} exceeds H_kv*d_v={H_kv * d_v}"
    assert rank + 1 < d_m

    D_STAR = d_m - 1
    DIAL_LO, DIAL_HI = rank, D_STAR
    B0 = math.sqrt(float(d_m))
    n_proto = min(1280, max(256, int(0.25 * cfg.d_mlp)))
    p_end = 1 + rank + n_proto
    assert p_end < cfg.d_mlp

    model = MSA2LM(cfg)
    init_weights(model, cfg, seed=0)
    rng = np.random.default_rng(seed)

    tok_emb = np.zeros((cfg.vocab_size, d_m), dtype=np.float32)
    tok_emb[:, :rank] = cons["tok_emb_u"]
    tok_emb[:, DIAL_LO:DIAL_HI] = rng.normal(0.0, dial_emb_std, size=(cfg.vocab_size, DIAL_HI - DIAL_LO)).astype(np.float32)
    tok_emb[:, D_STAR] = B0

    X_clean = []
    for ids in t_ids_list:
        xs = np.zeros((len(ids), d_m), dtype=np.float32)
        xs[:, :rank] = cons["tok_emb_u"][np.array(ids, dtype=np.int64)]
        xs[:, D_STAR] = B0
        X_clean.append(xs)

    fit_mask, val_mask = cons["fit_mask"], cons["val_mask"]
    half_R = d_R // 2
    thetas = [cfg.rope_base ** (-p / half_R) for p in range(half_R)]

    layer_metrics: List[dict] = []
    model.to(device).float()

    for n in range(cfg.n_layers):
        blk = model.blocks[n]
        X_in_cat = np.concatenate(X_clean, axis=0)
        XU = X_in_cat[:, :rank]

        wkv = np.zeros((H_kv * d_h, d_m), dtype=np.float32)
        wq = np.zeros((H_q * d_h, d_m), dtype=np.float32)
        c_rot = 1.0 / math.sqrt(half_R)

        def set_rope(h: int, delta: float, flo: int = 0, fhi: int = half_R, strength: float = 1.0):
            r0 = h * d_h
            for p in range(flo, fhi):
                ang = -delta * thetas[p]
                wq[r0 + 2 * p, D_STAR] = strength * math.cos(ang) / B0
                wq[r0 + 2 * p + 1, D_STAR] = strength * math.sin(ang) / B0

        group = H_q // H_kv
        chunk = (rank + H_kv - 1) // H_kv
        assert chunk <= d_v
        for kv_h in range(H_kv):
            r_lo = kv_h * chunk
            r_hi = min(rank, (kv_h + 1) * chunk)
            n_r = max(0, r_hi - r_lo)
            kv_row0 = kv_h * d_h
            for p in range(half_R):
                wkv[kv_row0 + 2 * p, D_STAR] = c_rot / B0
            if n_r > 0:
                u_rms_h = float(np.sqrt(np.mean(XU[:, r_lo:r_hi] ** 2))) + 1e-6
                v_scale_h = 1.0 / (math.sqrt(float(n_r)) * u_rms_h)
                wkv[kv_row0 + d_R : kv_row0 + d_R + n_r, r_lo:r_hi] = np.eye(n_r, dtype=np.float32) * v_scale_h
            if d_R + n_r < d_h:
                wkv[kv_row0 + d_R + n_r : kv_row0 + d_h, DIAL_LO:DIAL_HI] = rng.normal(
                    0.0, cfg.init_std, size=(d_h - (d_R + n_r), DIAL_HI - DIAL_LO)
                ).astype(np.float32)
            h0 = kv_h * group
            set_rope(h0 + 0, delta=1.0)
            if group >= 2:
                set_rope(h0 + 1, delta=2.0)
            if group >= 3:
                set_rope(h0 + 2, delta=0.5, flo=max(1, half_R // 4), fhi=max(2, (3 * half_R) // 4))
            if group >= 4 and n_r > 0:
                wq[(h0 + 3) * d_h + d_R : (h0 + 3) * d_h + d_R + n_r, r_lo:r_hi] = np.eye(n_r, dtype=np.float32) * v_scale_h

        with torch.no_grad():
            blk.attention.wq.weight.copy_(torch.from_numpy(wq))
            blk.attention.wkv.weight.copy_(torch.from_numpy(wkv))

        ctx_list = []
        with torch.no_grad():
            for x_s in X_clean:
                T = x_s.shape[0]
                cos_t, sin_t = rope_tables(T, d_R, cfg.rope_base, device)
                x_t = torch.from_numpy(x_s[None]).to(device)
                h_t = blk.attn_norm(x_t)
                q = apply_partial_rope(blk.attention.q_norm(blk.attention.wq(h_t).view(1, T, H_q, d_h)), cos_t, sin_t)
                q_t = q.transpose(1, 2)
                c = blk.attention.kv_norm(blk.attention.wkv(h_t).view(1, T, H_kv, d_h))
                k = apply_partial_rope(c, cos_t, sin_t)
                rep = H_q // H_kv
                k_t = k.transpose(1, 2).repeat_interleave(rep, dim=1)
                v_pad = c.transpose(1, 2).repeat_interleave(rep, dim=1)
                ctx = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_pad, is_causal=True)
                ctx = ctx[..., d_R:].transpose(1, 2).contiguous().view(T, H_q * d_v).cpu().numpy()
                ctx_list.append(ctx)

        C_cat = np.concatenate(ctx_list, axis=0)
        Y_tot = cons["H_cons"][n + 1] - X_in_cat[:, :rank]
        Cf = C_cat[fit_mask].astype(np.float64)
        Wo_u = np.linalg.solve(Cf.T @ Cf + 40.0 * np.eye(Cf.shape[1]), Cf.T @ Y_tot[fit_mask].astype(np.float64)).astype(np.float32)

        wo = np.zeros((d_m, H_q * d_v), dtype=np.float32)
        wo[:rank, :] = Wo_u.T
        with torch.no_grad():
            blk.attention.wo.weight.copy_(torch.from_numpy(wo))

        X_pa = [x_s + (c_s @ wo.T) for x_s, c_s in zip(X_clean, ctx_list)]
        Xpa_cat = np.concatenate(X_pa, axis=0)
        U_pa = Xpa_cat[:, :rank]
        Y_mlp = cons["H_cons"][n + 1] - U_pa

        gate = np.zeros((cfg.d_mlp, d_m), dtype=np.float32)
        up = np.zeros((cfg.d_mlp, d_m), dtype=np.float32)
        down = np.zeros((d_m, cfg.d_mlp), dtype=np.float32)

        s_lin = 10.0
        gate[0, D_STAR] = s_lin / B0
        up[0, D_STAR] = 1.0 / (B0 * s_lin)
        for j in range(rank):
            gate[1 + j, D_STAR] = s_lin / B0
            up[1 + j, j] = 1.0 / s_lin

        fit_idx = np.where(fit_mask)[0]
        p_sel = rng.choice(fit_idx, size=min(n_proto, len(fit_idx)), replace=False)
        U_norm_f = U_pa / (np.linalg.norm(U_pa, axis=1, keepdims=True) + 1e-6)
        C_p = U_norm_f[p_sel]
        rms_pa = float(np.sqrt(np.mean(np.sum(Xpa_cat ** 2, axis=1) / d_m)))
        u_mean_n = float(np.mean(np.linalg.norm(U_pa[fit_mask], axis=1))) + 1e-6
        beta_g = 3.0
        n_p_act = len(p_sel)
        p_end_act = 1 + rank + n_p_act
        for p in range(n_p_act):
            row = 1 + rank + p
            gate[row, :rank] = beta_g * C_p[p] * (rms_pa / u_mean_n)
            gate[row, D_STAR] = -0.35 * beta_g * rms_pa / B0
            up[row, :rank] = C_p[p] * (rms_pa / u_mean_n)
            up[row, D_STAR] = 0.20 * rms_pa / B0

        gate[p_end_act:, :D_STAR] = rng.normal(0.0, cfg.init_std, size=(cfg.d_mlp - p_end_act, D_STAR)).astype(np.float32)
        up[p_end_act:, :D_STAR] = rng.normal(0.0, cfg.init_std, size=(cfg.d_mlp - p_end_act, D_STAR)).astype(np.float32)

        H_pa_n = rms_np(Xpa_cat, cfg.norm_eps)
        G_act = H_pa_n @ gate[:p_end_act].T
        U_act = H_pa_n @ up[:p_end_act].T
        Phi_m = (G_act / (1.0 + np.exp(-np.clip(G_act, -20.0, 20.0)))) * U_act
        Pmf = Phi_m[fit_mask].astype(np.float64)
        W_dn = np.linalg.solve(Pmf.T @ Pmf + 25.0 * np.eye(p_end_act), Pmf.T @ Y_mlp[fit_mask].astype(np.float64)).astype(np.float32)
        down[:rank, :p_end_act] = W_dn.T

        with torch.no_grad():
            blk.mlp.gate.weight.copy_(torch.from_numpy(gate))
            blk.mlp.up.weight.copy_(torch.from_numpy(up))
            blk.mlp.down.weight.copy_(torch.from_numpy(down))

        X_next = []
        with torch.no_grad():
            for x_s in X_clean:
                T = x_s.shape[0]
                cos_t, sin_t = rope_tables(T, d_R, cfg.rope_base, device)
                out_t, _, _ = blk(torch.from_numpy(x_s[None]).to(device), None, cos_t, sin_t)
                X_next.append(out_t[0].cpu().numpy())
        X_clean = X_next

        Xo = np.concatenate(X_clean, axis=0)[:, :rank]
        tgt = cons["H_cons"][n + 1]
        vc = float(np.sum(Xo[val_mask] * tgt[val_mask]) / (np.linalg.norm(Xo[val_mask]) * np.linalg.norm(tgt[val_mask]) + 1e-9))
        layer_metrics.append({"layer": n, "val_cos": round(vc, 4)})
        print(f"  [Compile L{n:2d}/{cfg.n_layers - 1}] Rank-{rank} val_cos = {vc:.4f}", flush=True)

    # Exact bias-rail RMSNorm calibration
    X_fin_cat = np.concatenate(X_clean, axis=0)[fit_mask]
    dial_var_est = (DIAL_HI - DIAL_LO) * (dial_emb_std ** 2)
    rms_d_mean = float(np.mean(np.sqrt((np.sum(X_fin_cat ** 2, axis=1) + dial_var_est) / float(d_m) + cfg.norm_eps)))
    rms_r_mean = float(np.mean(np.sqrt(np.mean(X_fin_cat[:, :rank] ** 2, axis=1) + 1e-6)))
    rg = cons["readout_gain"]

    norm_final = np.ones((d_m,), dtype=np.float32)
    norm_final[:rank] = rg * (rms_d_mean / rms_r_mean)
    norm_final[D_STAR] = rg * (rms_d_mean / B0)

    lm_head = np.zeros((cfg.vocab_size, d_m), dtype=np.float32)
    lm_head[:, :rank] = cons["lm_head_u"]
    lm_head[:, D_STAR] = cons["lm_bias_u"]

    with torch.no_grad():
        model.tok_emb.weight.copy_(torch.from_numpy(tok_emb))
        model.norm_final.weight.copy_(torch.from_numpy(norm_final))
        model.lm_head.weight.copy_(torch.from_numpy(lm_head))

    return model, layer_metrics
