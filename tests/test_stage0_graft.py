"""Fast CPU unit tests verifying mathematical invariants of Stage-0 Spectral Grafting."""

from __future__ import annotations

import math

import numpy as np
import torch

from stage0_graft import (
    FORBIDDEN_UNSEEN,
    PRESETS,
    build_fitwide_consensus,
    compile_stage0_model,
    get_tagged_anchors,
)


def _make_synthetic_donors(cfg, t_ids_list, r_fit: int = 96, seed: int = 7):
    rng = np.random.default_rng(seed)
    n_tok = sum(len(x) for x in t_ids_list)
    base_Z = [rng.normal(0, 1, size=(n_tok, r_fit)).astype(np.float32) for _ in range(cfg.n_layers + 1)]
    base_E = rng.normal(0, 1, size=(cfg.vocab_size, r_fit)).astype(np.float32)
    base_H = rng.normal(0, 0.2, size=(cfg.vocab_size, r_fit)).astype(np.float32)

    data = {}
    for mk in ("donorA", "donorB"):
        Q, _ = np.linalg.qr(rng.normal(0, 1, size=(r_fit, r_fit)))
        Q = Q.astype(np.float32)
        data[mk] = {
            "Z_pca": [(z + rng.normal(0, 0.12, z.shape).astype(np.float32)) @ Q for z in base_Z],
            "emb_pca": (base_E + rng.normal(0, 0.08, base_E.shape).astype(np.float32)) @ Q,
            "H_last_svd_u": base_Z[-1] @ Q,
            "head_last_svd": base_H @ Q,
        }
    return data


def test_fitwide_procrustes_recovers_rotated_consensus():
    cfg = PRESETS["mini"]
    rng = np.random.default_rng(11)
    t_ids_list = [rng.integers(1, cfg.vocab_size, size=32).tolist() for _ in range(16)]
    data = _make_synthetic_donors(cfg, t_ids_list, r_fit=96, seed=11)

    cons = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_layers, r_fit=96, rank=64, device=torch.device("cpu"))
    assert cons["shared_var_pct"] > 90.0, f"Expected high Procrustes recovery, got {cons['shared_var_pct']}"
    assert len(cons["H_cons"]) == cfg.n_layers + 1
    assert cons["tok_emb_u"].shape == (cfg.vocab_size, 64)
    assert cons["lm_head_u"].shape == (cfg.vocab_size, 64)
    assert 0.3 <= cons["readout_gain"] <= 2.5


def test_closed_form_stage0_compile_fp32_bf16_parity_and_ballast_rail():
    cfg = PRESETS["mini"]
    rng = np.random.default_rng(7)
    t_ids_list = [rng.integers(1, cfg.vocab_size, size=32).tolist() for _ in range(16)]
    data = _make_synthetic_donors(cfg, t_ids_list, r_fit=96, seed=7)

    rank = 64
    dev = torch.device("cpu")
    cons = build_fitwide_consensus(["donorA", "donorB"], data, t_ids_list, cfg.n_layers, r_fit=96, rank=rank, device=dev)
    model, layer_metrics = compile_stage0_model(cfg, cons, t_ids_list, rank=rank, device=dev)

    # 1. Exact constant ballast rail B0 = sqrt(d_model) at column d_model - 1
    d_star = cfg.d_model - 1
    expected_b0 = math.sqrt(float(cfg.d_model))
    rail_col = model.tok_emb.weight[:, d_star]
    assert torch.allclose(rail_col, torch.full_like(rail_col, expected_b0), atol=1e-4)

    # 2. lm_head writes strictly into [0:rank) and ballast bias rail d_star (free complement is untouched 0)
    free_slice = model.lm_head.weight[:, rank:d_star]
    assert float(free_slice.abs().max().item()) == 0.0

    # 3. Every compiled layer produces finite validation cosine metrics
    assert len(layer_metrics) == cfg.n_layers
    for lm in layer_metrics:
        assert math.isfinite(lm["val_cos"])

    # 4. FP32 and BF16 Step-0 forward passes agree tightly with no numerical blowup
    t_i = torch.tensor([t_ids_list[5]], dtype=torch.long)
    with torch.no_grad():
        lg32 = model(t_i[:, :-1])
        ce32 = float(torch.nn.functional.cross_entropy(lg32[0], t_i[0, 1:]))
        lg16 = model.to(torch.bfloat16)(t_i[:, :-1]).float()
        ce16 = float(torch.nn.functional.cross_entropy(lg16[0], t_i[0, 1:]))
    assert math.isfinite(ce32) and math.isfinite(ce16)
    assert abs(ce32 - ce16) < 0.05, f"FP32/BF16 mismatch: {ce32:.4f} vs {ce16:.4f}"


def test_anchor_suite_structure_and_disjointness():
    tagged = get_tagged_anchors()
    assert len(tagged) >= 120
    domains = {tag for tag, _ in tagged}
    assert domains == {"dialogue_think", "multilingual", "narrative_coref", "knowledge_reasoning"}
    # Knowledge/reasoning anchors remain strictly disjoint from FORBIDDEN_UNSEEN eval vocabulary
    for tag, txt in tagged:
        if tag == "knowledge_reasoning":
            low = txt.lower()
            for term in FORBIDDEN_UNSEEN:
                assert term not in low, f"Anchor leaked forbidden eval term {term!r}"


def test_cli_dry_run_offline():
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import compile_stage0

    res = compile_stage0.run_dry_run_local()
    assert res["shared_var_pct"] > 85.0
    assert res["diff"] < 0.05
