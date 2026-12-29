"""Sink-free centered Orthogonal Procrustes and Fit-Wide Generalized Procrustes Analysis (GPA).

Computes cross-architecture shared latent trajectories across donor models of arbitrary
depths, widths, and tokenizers while protecting strictly against centroid inflation and
train/val leakage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import minimize_scalar


def rms_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Root-mean-square normalization along the trailing feature axis."""
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)


def compress_to_top_pca(
    H_cat: Sequence[np.ndarray],
    fit_sf: np.ndarray,
    max_modes: int = 512,
) -> dict:
    """Unit-sphere normalize, depth-center, RMS-scale on `fit_sf`, and project onto top-`max_modes` PCA."""
    n_depths = len(H_cat)
    sub_idx = np.where(fit_sf)[0][::2]
    H_norm_all = []
    blocks = []
    for s in range(n_depths):
        X = H_cat[s]
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        mu = Xn[fit_sf].mean(axis=0, keepdims=True)
        Xc = Xn - mu
        rms = float(np.sqrt(np.mean(np.sum(Xc[fit_sf] ** 2, axis=1)))) + 1e-8
        H_std = (Xc / rms).astype(np.float32)
        H_norm_all.append(H_std)
        blocks.append(H_std[sub_idx])

    S = np.concatenate(blocks, axis=0)
    if torch.cuda.is_available():
        St = torch.from_numpy(S).to("cuda", dtype=torch.float32)
        cov_t = (St.T @ St) / float(S.shape[0])
        evals_t, evecs_t = torch.linalg.eigh(cov_t.double())
        evals = evals_t.cpu().numpy()[::-1]
        evecs = evecs_t.cpu().numpy()[:, ::-1]
        del St, cov_t, evals_t, evecs_t
        torch.cuda.empty_cache()
    else:
        cov = (S.T.astype(np.float64) @ S.astype(np.float64)) / float(S.shape[0])
        evals, evecs = np.linalg.eigh(cov)
        evals = evals[::-1]
        evecs = evecs[:, ::-1]

    K = min(max_modes, evecs.shape[1])
    V_K = evecs[:, :K].astype(np.float32)
    Z_pca = [np.matmul(H_norm_all[s], V_K).astype(np.float16) for s in range(n_depths)]
    return {"Z_pca": Z_pca, "evals": evals.astype(np.float32), "K": K}


def calibrate_readout_gain(
    H_last: np.ndarray,
    y: np.ndarray,
    lm_head_u: np.ndarray,
    lm_bias_u: np.ndarray,
    device: torch.device,
) -> float:
    """Fit-only 1D scalar gain calibration for Step-0 ridge `lm_head` logits."""
    Hn = rms_np(H_last, 1e-6)
    if len(y) > 2048:
        idx = np.linspace(0, len(y) - 1, 2048, dtype=np.int64)
        Hn, y = Hn[idx], y[idx]
    with torch.no_grad():
        hn_t = torch.from_numpy(Hn).to(device, dtype=torch.float32)
        hw_t = torch.from_numpy(lm_head_u).to(device, dtype=torch.float32)
        hb_t = torch.from_numpy(lm_bias_u).to(device, dtype=torch.float32)
        y_t = torch.from_numpy(y).to(device, dtype=torch.long)
        lg_base = hn_t @ hw_t.T + hb_t[None, :]

        def loss_fn(g: float) -> float:
            return float(torch.nn.functional.cross_entropy(lg_base * g, y_t).item())

        opt = minimize_scalar(loss_fn, bounds=(0.3, 2.5), method="bounded")
    return float(opt.x)


def build_fitwide_consensus(
    donor_keys: Sequence[str],
    data: Dict[str, dict],
    t_ids_list: Sequence[Sequence[int]],
    n_layers: int,
    r_fit: int,
    rank: int,
    device: torch.device,
    gpa_iters: int = 12,
) -> dict:
    """Fit-Wide GPA in `r_fit` -> Consensus Principal Axes -> Truncate to `rank`.

    Returns depth-wise consensus trajectory `H_cons[0..n_layers]`, scale-matched
    `tok_emb_u [V, rank]`, closed-form ridge `lm_head_u [V, rank]` + `lm_bias_u [V]`,
    fit-only `readout_gain`, held-out ceiling NLL/PPL, and `shared_var_pct`.
    """
    donor_keys = list(donor_keys)
    N_mod = len(donor_keys)
    all_ids = np.concatenate([np.array(x, dtype=np.int64) for x in t_ids_list])
    val_idx = set(range(5, len(t_ids_list), 7))
    fit_mask = np.concatenate(
        [np.full(len(t_ids_list[i]), i not in val_idx, dtype=bool) for i in range(len(t_ids_list))]
    )
    val_mask = ~fit_mask
    sink_free = np.concatenate([np.arange(len(ids)) >= 1 for ids in t_ids_list])
    fit_sf = fit_mask & sink_free
    val_sf = val_mask & sink_free

    univ_scale = np.linspace(1.0, 8.0, n_layers + 1).astype(np.float32)
    sub_idx = np.where(fit_sf)[0][::2]

    Z_stack = {}
    for mk in donor_keys:
        Z_stack[mk] = np.concatenate(
            [data[mk]["Z_pca"][s][sub_idx, :r_fit] for s in range(n_layers + 1)], axis=0
        ).astype(np.float64)

    if N_mod == 1:
        cons_z = Z_stack[donor_keys[0]].copy()
        R_gpa = {donor_keys[0]: np.eye(r_fit, dtype=np.float64)}
    else:
        cons_z = Z_stack[donor_keys[0]].copy()
        R_gpa = {mk: np.eye(r_fit, dtype=np.float64) for mk in donor_keys}
        for _ in range(gpa_iters):
            al = []
            for mk in donor_keys:
                Rm, _ = orthogonal_procrustes(Z_stack[mk], cons_z)
                R_gpa[mk] = Rm
                al.append(Z_stack[mk] @ Rm)
            cons_z = np.mean(al, axis=0)

    # Rotate into Consensus Principal Axes 1..r_fit, then slice top `rank`
    ccov = (cons_z.T @ cons_z) / float(cons_z.shape[0])
    _, cevec = np.linalg.eigh(ccov)
    cevec = cevec[:, ::-1]
    Rot_r = {mk: (R_gpa[mk] @ cevec[:, :rank]).astype(np.float32) for mk in donor_keys}

    H_cons = []
    U0_models = {}
    val_shared = []
    for s in range(n_layers + 1):
        proj_s = []
        for mk in donor_keys:
            Hu = (data[mk]["Z_pca"][s][:, :r_fit] @ Rot_r[mk]).astype(np.float32)
            proj_s.append(Hu)
            if s == 0:
                U0_models[mk] = Hu
        H_bar = np.mean(proj_s, axis=0)
        cur_rms = float(np.sqrt(np.mean(np.sum(H_bar[fit_sf] ** 2, axis=1)))) + 1e-8
        H_cons.append((H_bar * (univ_scale[s] / cur_rms)).astype(np.float32))
        if s > 0 and N_mod > 1:
            e_sh = float(np.sum(H_bar[val_sf] ** 2))
            e_dp = float(np.mean([np.sum((p[val_sf] - H_bar[val_sf]) ** 2) for p in proj_s]))
            val_shared.append(100.0 * e_sh / (e_sh + e_dp + 1e-9))

    # Scale-matched consensus tok_emb_u [V, rank]
    V = data[donor_keys[0]]["emb_pca"].shape[0]
    fit_ids = all_ids[fit_sf]
    tok_emb_u = np.zeros((V, rank), dtype=np.float32)
    for mk in donor_keys:
        e_p = (data[mk]["emb_pca"][:, :r_fit] @ Rot_r[mk]).astype(np.float32)
        e_fit = e_p[fit_ids]
        e_mu = e_fit.mean(axis=0, keepdims=True)
        e_rms = float(np.sqrt(np.mean(np.sum((e_fit - e_mu) ** 2, axis=1)))) + 1e-8
        h0_rms = float(np.sqrt(np.mean(np.sum(U0_models[mk][fit_sf] ** 2, axis=1)))) + 1e-8
        tok_emb_u += (1.0 / N_mod) * ((e_p - e_mu) * (h0_rms / e_rms))
    te_rms = float(np.sqrt(np.mean(np.sum(tok_emb_u[fit_ids] ** 2, axis=1)))) + 1e-8
    h0_tgt = float(np.sqrt(np.mean(np.sum(H_cons[0][fit_sf] ** 2, axis=1)))) + 1e-8
    tok_emb_u *= h0_tgt / te_rms

    # Closed-form ridge ensemble lm_head [rank + 1, V]
    H_last = H_cons[n_layers]
    H_last_n = rms_np(H_last, 1e-6)
    Phi_lm = np.concatenate([H_last_n, np.ones((H_last_n.shape[0], 1), dtype=np.float32)], axis=1)
    fit_idx_all = np.where(fit_mask)[0]
    reg = 25.0 * max(1.0, rank / 64.0)

    A_lm = Phi_lm[fit_idx_all].T.astype(np.float64) @ Phi_lm[fit_idx_all].astype(np.float64)
    A_lm[np.diag_indices(rank + 1)] += reg

    with torch.no_grad():
        B_lm_t = torch.zeros((rank + 1, V), device=device, dtype=torch.float32)
        heads_gpu = {
            mk: torch.from_numpy(data[mk]["head_last_svd"]).to(device, dtype=torch.float32) for mk in donor_keys
        }
        phi_gpu = torch.from_numpy(Phi_lm).to(device, dtype=torch.float32)
        for st in range(0, len(fit_idx_all), 512):
            idx = fit_idx_all[st : st + 512]
            L_avg = torch.zeros((len(idx), V), device=device, dtype=torch.float32)
            for mk in donor_keys:
                hu = torch.from_numpy(data[mk]["H_last_svd_u"][idx]).to(device, dtype=torch.float32)
                Lm = hu @ heads_gpu[mk].T
                Lm = Lm - Lm.mean(dim=1, keepdim=True)
                L_avg.add_(Lm, alpha=1.0 / N_mod)
            B_lm_t.add_(phi_gpu[idx].T @ L_avg)
        del heads_gpu, phi_gpu
        B_lm = B_lm_t.double().cpu().numpy()
        del B_lm_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    W_lm = np.linalg.solve(A_lm, B_lm).astype(np.float32)
    lm_head_u = W_lm[:rank].T.copy()
    lm_bias_u = W_lm[rank].copy()

    # Held-out ceiling NLL/PPL & fit-only scalar gain calibration
    lens = [len(x) for x in t_ids_list]
    offs = np.concatenate([[0], np.cumsum(lens)])
    val_nlls, fit_h_l, fit_y_l = [], [], []
    with torch.no_grad():
        W_lm_t = torch.from_numpy(W_lm).to(device, dtype=torch.float32)
        for i, ids in enumerate(t_ids_list):
            if len(ids) < 2:
                continue
            sl = slice(offs[i], offs[i + 1] - 1)
            y = np.array(ids[1:], dtype=np.int64)
            if i in val_idx:
                lg = torch.from_numpy(Phi_lm[sl]).to(device, dtype=torch.float32) @ W_lm_t
                y_t = torch.from_numpy(y).to(device, dtype=torch.long)
                val_nlls.extend(torch.nn.functional.cross_entropy(lg, y_t, reduction="none").cpu().tolist())
            else:
                fit_h_l.append(H_last[sl])
                fit_y_l.append(y)
        del W_lm_t

    ceil_nll = float(np.mean(val_nlls))
    rg = calibrate_readout_gain(
        np.concatenate(fit_h_l, axis=0), np.concatenate(fit_y_l, axis=0), lm_head_u, lm_bias_u, device
    )
    sh_mean = float(np.mean(val_shared)) if val_shared else 100.0
    print(
        f"  [N={N_mod} FitWide R={r_fit}->Rank-{rank}] Val Ceiling NLL={ceil_nll:.3f} "
        f"(PPL={math.exp(min(20.0, ceil_nll)):.1f}) | SharedVar={sh_mean:.1f}% | gain={rg:.3f}",
        flush=True,
    )

    return {
        "H_cons": H_cons,
        "tok_emb_u": tok_emb_u,
        "lm_head_u": lm_head_u,
        "lm_bias_u": lm_bias_u,
        "readout_gain": rg,
        "ceiling_nll": round(ceil_nll, 4),
        "ceiling_ppl": round(math.exp(min(20.0, ceil_nll)), 2),
        "shared_var_pct": round(sh_mean, 2),
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "val_idx": val_idx,
    }


def fit_gpa_and_eval(
    donor_keys: Sequence[str],
    data: Dict[str, dict],
    fit_sf: np.ndarray,
    val_sf: np.ndarray,
    tag_per_tok: np.ndarray,
    n_grid: int,
    lo: int,
    hi: int,
    null_key: Optional[str] = "rand_null",
):
    """Fit GPA on PCA band `[lo:hi]` strictly on `fit_sf` and return an evaluator for held-out `val_sf`."""
    donor_keys = list(donor_keys)
    r = hi - lo
    sub_idx = np.where(fit_sf)[0][::2]
    Z_stack = {}
    for mk in donor_keys:
        Z_stack[mk] = np.concatenate(
            [data[mk]["Z_pca"][s][sub_idx, lo:hi] for s in range(n_grid + 1)], axis=0
        ).astype(np.float64)

    cons = Z_stack[donor_keys[0]].copy()
    R_gpa = {mk: np.eye(r, dtype=np.float64) for mk in donor_keys}
    for _ in range(12):
        al = []
        for mk in donor_keys:
            Rm, _ = orthogonal_procrustes(Z_stack[mk], cons)
            R_gpa[mk] = Rm
            al.append(Z_stack[mk] @ Rm)
        cons = np.mean(al, axis=0)

    ccov = (cons.T @ cons) / float(cons.shape[0])
    _, cevec = np.linalg.eigh(ccov)
    cevec = cevec[:, ::-1]
    Rot = {mk: (R_gpa[mk] @ cevec).astype(np.float32) for mk in donor_keys}

    Rot_null = None
    if null_key and null_key in data:
        Z_null = np.concatenate(
            [data[null_key]["Z_pca"][s][sub_idx, lo:hi] for s in range(n_grid + 1)], axis=0
        ).astype(np.float64)
        Rn, _ = orthogonal_procrustes(Z_null, cons)
        Rot_null = (Rn @ cevec).astype(np.float32)

    def eval_sub_slice(s_lo: int, s_hi: int) -> dict:
        N_m = len(donor_keys)
        domains = sorted(set(tag_per_tok.tolist()))
        sh_all, null_c = [], []
        sh_dom: Dict[str, List[float]] = {d: [] for d in domains}
        pcos = np.zeros((N_m, N_m), dtype=np.float64)
        for s in range(1, n_grid + 1):
            projs = [data[mk]["Z_pca"][s][val_sf, lo:hi] @ Rot[mk][:, s_lo:s_hi] for mk in donor_keys]
            H_bar = np.mean(projs, axis=0)
            es = float(np.sum(H_bar ** 2))
            ed = float(np.mean([np.sum((p - H_bar) ** 2) for p in projs]))
            sh_all.append(100.0 * es / (es + ed + 1e-9))
            val_tags = tag_per_tok[val_sf]
            for d in domains:
                dm = val_tags == d
                if dm.any():
                    esd = float(np.sum(H_bar[dm] ** 2))
                    edd = float(np.mean([np.sum((p[dm] - H_bar[dm]) ** 2) for p in projs]))
                    sh_dom[d].append(100.0 * esd / (esd + edd + 1e-9))
            Pn = [p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in projs]
            for a in range(N_m):
                for b in range(N_m):
                    pcos[a, b] += float(np.mean(np.sum(Pn[a] * Pn[b], axis=1))) / n_grid
            if Rot_null is not None:
                Hn = data[null_key]["Z_pca"][s][val_sf, lo:hi] @ Rot_null[:, s_lo:s_hi]
                Hn_n = Hn / (np.linalg.norm(Hn, axis=1, keepdims=True) + 1e-8)
                Hb_n = H_bar / (np.linalg.norm(H_bar, axis=1, keepdims=True) + 1e-8)
                null_c.append(float(np.mean(np.sum(Hn_n * Hb_n, axis=1))))
        off = pcos[~np.eye(N_m, dtype=bool)]
        return {
            "shared_var_pct": round(float(np.mean(sh_all)), 2),
            "shared_var_by_domain": {d: round(float(np.mean(v)), 2) for d, v in sh_dom.items() if v},
            "mean_cos": round(float(off.mean()), 4),
            "min_cos": round(float(off.min()), 4),
            "max_cos": round(float(off.max()), 4),
            "null_cos": round(float(np.mean(null_c)), 4) if null_c else None,
            "pairwise_cos": [[round(float(x), 4) for x in row] for row in pcos],
        }

    return eval_sub_slice, Rot
