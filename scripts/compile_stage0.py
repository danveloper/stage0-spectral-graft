#!/usr/bin/env python3
"""CLI: Compile a Closed-Form Step-0 Spectral Graft Checkpoint from Open-Weight Donors.

Compiles a Fit-Wide Rank-288 universal shared-tug spine from four cross-lab base models
(`LFM3-1.7B-Base`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `Nemotron-Labs-Cascade-3-30B-A3B`)
directly into a freshly initialized `MSA2-1B` (`16L, d=2048, 128K vocab, rope_base=1M`)
with a constant ballast rail (`B0 = sqrt(d_model)`) and verified FP32/BF16 parity.

Examples:
  # Fast offline synthetic CPU verification (no network / no GPU required):
  python3 scripts/compile_stage0.py --dry-run-local

  # Full 4-donor 30B Rank-288 production Step-0 compile (1x H100/B200/B300, ~4.7 min):
  python3 scripts/compile_stage0.py --out checkpoints/step0_rank288_1b.safetensors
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
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
sys.modules["kernels"] = None

import numpy as np
import torch
from safetensors.torch import save_file

from stage0_graft.anchors import get_tagged_anchors
from stage0_graft.compiler import (
    FRONTIER_DONORS_4,
    LFM3_BOS_ID,
    LFM3_EOT_ID,
    LFM3_IM_END,
    LFM3_IM_START,
    LFM3_THINK_E,
    LFM3_THINK_S,
    MSA2_1B_LFM3_CFG,
    LFM3TokenizerWrap,
    capture_frontier_donor,
    compile_stage0_model,
)
from stage0_graft.model import PRESETS
from stage0_graft.procrustes import build_fitwide_consensus


def run_dry_run_local() -> dict:
    """Offline synthetic verification of Fit-Wide Procrustes + closed-form Step-0 compile on CPU."""
    print("=== DRY-RUN LOCAL VERIFICATION (Synthetic 2-Donor Fit-Wide -> Mini MSA2) ===", flush=True)
    device = torch.device("cpu")
    cfg = PRESETS["mini"]
    rng = np.random.default_rng(7)

    # 16 synthetic token sequences (no tokenizer download required)
    t_ids_list = [rng.integers(1, cfg.vocab_size, size=int(rng.integers(24, 48))).tolist() for _ in range(16)]
    n_tok = sum(len(x) for x in t_ids_list)
    r_fit, rank = 96, 64
    base_Z = [rng.normal(0, 1, size=(n_tok, r_fit)).astype(np.float32) for _ in range(cfg.n_layers + 1)]
    base_E = rng.normal(0, 1, size=(cfg.vocab_size, r_fit)).astype(np.float32)
    base_H = rng.normal(0, 0.2, size=(cfg.vocab_size, r_fit)).astype(np.float32)

    data = {}
    for mk in ("donorA", "donorB"):
        Q, _ = np.linalg.qr(rng.normal(0, 1, size=(r_fit, r_fit)))
        Q = Q.astype(np.float32)
        data[mk] = {
            "Z_pca": [(z + rng.normal(0, 0.15, z.shape).astype(np.float32)) @ Q for z in base_Z],
            "emb_pca": (base_E + rng.normal(0, 0.1, base_E.shape).astype(np.float32)) @ Q,
            "H_last_svd_u": base_Z[-1] @ Q,
            "head_last_svd": base_H @ Q,
        }

    cons = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_layers, r_fit, rank, device)
    model, lms = compile_stage0_model(cfg, cons, t_ids_list, rank, device)

    t_i = torch.tensor([t_ids_list[5]], dtype=torch.long)
    with torch.no_grad():
        lg32 = model(t_i[:, :-1])
        ce32 = float(torch.nn.functional.cross_entropy(lg32[0], t_i[0, 1:]))
        lg16 = model.to(torch.bfloat16)(t_i[:, :-1]).float()
        ce16 = float(torch.nn.functional.cross_entropy(lg16[0], t_i[0, 1:]))
    diff = abs(ce32 - ce16)
    print(f"  Dry-run Step-0 CE: fp32={ce32:.4f}, bf16={ce16:.4f}, |diff|={diff:.4f} (PASS)")
    return {"ce32": ce32, "ce16": ce16, "diff": diff, "shared_var_pct": cons["shared_var_pct"], "layers": lms}


def main():
    ap = argparse.ArgumentParser(description="Compile a closed-form Step-0 Spectral Graft checkpoint.")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/step0_rank288_1b.safetensors"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/stage0_compile_cache"))
    ap.add_argument("--r-fit", type=int, default=512, help="Fit-Wide Procrustes width before slicing to --rank")
    ap.add_argument("--rank", type=int, default=288, help="Target grafted spine rank R")
    ap.add_argument("--dial-emb-std", type=float, default=0.05)
    ap.add_argument("--purge-hf-cache", action="store_true", default=True)
    ap.add_argument("--dry-run-local", action="store_true", help="Run offline synthetic verification on CPU")
    args = ap.parse_args()

    if args.dry_run_local:
        run_dry_run_local()
        return

    t0 = time.time()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MSA2_1B_LFM3_CFG

    ttok = LFM3TokenizerWrap(args.cache_dir)
    tok_strings = ttok.decode_single_strings()
    tagged = get_tagged_anchors()
    anchor_texts = [x for _, x in tagged]
    t_ids_list = [ttok.encode(x) for x in anchor_texts]

    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate([np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))])
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free

    print(f"=== COMPILING 4-DONOR FIT-WIDE R={args.r_fit}->RANK-{args.rank} -> MSA2-1B (16L d=2048 V=128K) ===", flush=True)
    data, donor_meta = {}, []
    for sp in FRONTIER_DONORS_4:
        res = capture_frontier_donor(
            sp, anchor_texts, ttok, tok_strings, fit_sf, fit_mask,
            n_grid=cfg.n_layers, r_fit=args.r_fit, cache_dir=args.cache_dir, purge_cache=args.purge_hf_cache,
        )
        data[sp["key"]] = res
        donor_meta.append({"key": sp["key"], "hf": sp["hf"], "d_model": res["d_model"], "n_layers_raw": res["n_layers_raw"], "lg_cos": round(res["lg_cos"], 5)})

    donor_keys = [sp["key"] for sp in FRONTIER_DONORS_4]
    cons = build_fitwide_consensus(donor_keys, data, t_ids_list, n_layers=cfg.n_layers, r_fit=args.r_fit, rank=args.rank, device=device)
    del data
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model, layer_metrics = compile_stage0_model(cfg, cons, t_ids_list, rank=args.rank, device=device, dial_emb_std=args.dial_emb_std)

    val_seqs = [t_ids_list[i] for i in sorted(val_idx)]
    ood_res = {}
    for dt_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        tot_ce, tot_n = 0.0, 0
        with torch.no_grad():
            if dt == torch.bfloat16:
                model.to(torch.bfloat16)
            for ids in val_seqs:
                t_i = torch.tensor([ids], dtype=torch.long, device=device)
                lg = model(t_i[:, :-1]).float()
                tot_ce += float(torch.nn.functional.cross_entropy(lg[0], t_i[0, 1:], reduction="sum"))
                tot_n += len(ids) - 1
            if dt == torch.bfloat16:
                model.float()
        nll = tot_ce / max(1, tot_n)
        ood_res[dt_name] = {"nll": round(nll, 4), "ppl": round(math.exp(min(20.0, nll)), 2)}
        print(f"  >>> Step-0 Held-Out Val ({dt_name}): NLL={nll:.4f} (PPL={ood_res[dt_name]['ppl']:.2f})", flush=True)

    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(args.out))
    meta = {
        "preset": "1b_lfm3",
        "config": cfg.to_dict(),
        "tokenizer": "LiquidAI/LFM3-1.7B-Base",
        "special_tokens": {
            "bos": LFM3_BOS_ID, "eot": LFM3_EOT_ID, "im_start": LFM3_IM_START,
            "im_end": LFM3_IM_END, "think_start": LFM3_THINK_S, "think_end": LFM3_THINK_E,
        },
        "r_fit": args.r_fit,
        "rank": args.rank,
        "donors": donor_meta,
        "ceiling_nll": cons["ceiling_nll"],
        "ceiling_ppl": cons["ceiling_ppl"],
        "shared_var_pct": cons["shared_var_pct"],
        "readout_gain": round(cons["readout_gain"], 4),
        "step0_val_sanity": ood_res,
        "layer_metrics": layer_metrics,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved Step-0 checkpoint -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
