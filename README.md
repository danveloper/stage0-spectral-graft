# Stage-0 Spectral Graft

**Closed-Form Cross-Model Latent Subspace Grafting for Randomly Initialized LLMs**

[![License](https://img.shields.io/badge/License-WTFPL-blue.svg)](LICENSE)
[![Step-0 Compile](https://img.shields.io/badge/Compile_Time-4.7_min_(1x_GPU)-0f766e.svg)](#3-verified-stage-0-compilation-receipt-4-donors--125b-target)
[![Multiplicative Speedup](https://img.shields.io/badge/150M_Pretrain_Gain-1.48x_to_2.15x-2563eb.svg)](#4-controlled-proof-pure-multiplicative-sample-efficiency)
[![Companion Work](https://img.shields.io/badge/Companion-High--Mode%20Spectral%20Writes-38bdf8.svg)](https://github.com/danveloper/high-mode-spectral-writes)

<p align="center">
  <img src="assets/fig1_cross_model_tug.png" alt="Cross-Model Latent Tug Geometry Across 2019–2026 and 30B Frontier Models" width="100%" />
</p>

Independently trained language models spanning different labs, years, tokenizers, and architectures — dense Transformers, pure state-space `Mamba-370M`, Mamba-2 + MoE hybrids, ShortConv hybrids, and GatedDeltaNet models — converge onto a shared low-to-mid-rank **dynamical "tug" geometry**: both their residual states $H_\ell$ and layer-to-layer updates $\Delta H_\ell = H_{\ell+1} - H_\ell$ align up to an orthogonal rotation.

**Stage-0 Spectral Graft** extracts that shared Rank-$R$ consensus trajectory from open-weight donor LLMs via **sink-free Fit-Wide Generalized Procrustes Analysis** and **compiles it directly into every weight matrix of a randomly initialized target LLM in closed form** — embeddings, attention projections, SwiGLU MLPs, RMSNorm scales, and readout head — before Step 1 of gradient descent.

Compiling a 4-donor `30B`-class Rank-288 spine into a `1.25B` (`16L, d=2048, 128K vocab`) target takes **4.7 minutes on a single GPU** with pure linear algebra (`SharedVar = 75.8%`, `86%` of hidden width left free and orthogonal to specialize during downstream pretraining).

---

## 1. How Stage-0 Grafting Works

### Step 1: Sink-Free Centered Procrustes & Fit-Wide Consensus (`stage0_graft/procrustes.py`)
Raw residual-stream comparison across heterogeneous models is dominated by 1–2 massive-activation / attention-sink spikes. We align donors cleanly across mismatched widths ($d_m \in [768, 6656]$) and distinct tokenizers on a balanced 132-passage anchor set (`stage0_graft/anchors.py`, strict train/val passage split):
1. **Word-Span Alignment:** Map subword activations at matching character span boundaries across depth-normalized layers $u \in [0, 1]$.
2. **Unit-Sphere Centering:** Subtract the fit-set mean $\mu_m$, normalize onto the unit hypersphere $\hat{x}_m = (x_m - \mu_m) / \|x_m - \mu_m\|_2$, and project onto top-$K$ (`K = 512`) fit-set principal components.
3. **Fit-Wide GPA (`R_fit = 512 → Rank-R`):** Solve orthogonal rotations $Q_m \in O(R_{\text{fit}})$ strictly on fit tokens via Generalized Procrustes Analysis, rotate into Consensus Principal Axes, and slice the top $R$ shared modes (`R = 288` at 1B). Fitting wide at `512` before slicing to `288` lifts core Modes `1..64` alignment by **`+0.120`** by giving Procrustes enough degrees of freedom to untangle shared features from mixed PCs.

### Step 2: Ballast-Rail Residual Partition & Closed-Form Compilation (`stage0_graft/compiler.py`)
The target model's hidden width $d_{\text{model}}$ is partitioned into three strictly orthogonal regions:

$$h_t \;=\; \Big[\,\underbrace{h_t^{[0:R)}}_{\text{Grafted Spine}} \; ; \; \underbrace{h_t^{[R:d-1)}}_{\text{Free Complement (86\%)}} \; ; \; \underbrace{B_0}_{\text{Ballast Rail}}\,\Big], \qquad B_0 = \sqrt{d_{\text{model}}}$$

Reserving column $d - 1$ as a constant ballast rail ($B_0 = \sqrt{d_{\text{model}}}$) stabilizes the RMSNorm denominator across tokens and depths so residual updates remain gauge-invariant at Step 0 in both `FP32` and `BF16`:
- **Embeddings (`tok_emb`):** Columns `[0:R)` receive scale-matched multi-donor consensus embeddings mapped onto the target tokenizer; `[R:d-1)` receive small Gaussian weights (`std = 0.05`); column `d - 1` holds $B_0$.
- **Attention (`wq`, `wkv`, `wo`):** GQA heads are initialized with RoPE-targeted relative offsets and non-rotary value pass-throughs over `[0:R)`, then `wo` is solved via Tikhonov ridge regression to apply the layer-wise consensus tug $\Delta \bar{H}_\ell$.
- **SwiGLU MLP (`gate`, `up`, `down`):** Dedicated linear pass-through units plus fit-anchor prototype neurons seed the active slice, `down` is solved via ridge regression for the post-attention residual $\Delta \bar{H}_\ell$, and the remaining $>65\%$ of MLP neurons stay freshly initialized random weights.
- **Readout (`norm_final`, `lm_head`):** `lm_head` solves closed-form ridge regression against the multi-donor ensemble logit targets (storing unigram log-bias in ballast column `d - 1`), paired with exact bias-rail RMSNorm calibration and fit-only 1D gain scaling.

---

## 2. Cross-Model Alignment Results (`results/frontier_30b_spectral_results.json`)

### Seven Years & Nine Architectures (`2019–2026`, Modes `1–64`)
Across 9 distinct open-weight models — dense Transformers (`GPT-2-Med`, `Pythia-410M`, `SmolLM2-360M`), pure state-space `Mamba-370M`, Mamba-2 hybrids (`Falcon-H1-0.5B`, `Granite-4-350M`), ShortConv hybrids (`LFM2.5-230M`), and DeltaNet hybrids (`Olmicro-275M`, `Qwen3.5-0.8B`) — held-out pairwise cosine averages **`0.880`** on residual states $H$ and **`0.811`** on raw layer tug $\Delta H$ (vs. `0.297 / 0.291` untrained null). Pure-SSM `Mamba-370M` aligns at **`0.922`** with both `GPT-2` and `Qwen3.5`.

### Scaling to 27B–30B Frontier Models (`Modes 1–512`)
Extending the centered Procrustes audit to four late-2026 frontier models plus `LFM3-1.7B-Base` and an untrained `24L d=2048` null control confirms that shared structure deepens sharply with scale:

| Consensus Band (`Fit R = 512`) | 30B Base Triad Pairwise Cos | `Qwen3.8 ↔ Muse-30B` | Untrained Null | Signal / Null |
| :--- | :---: | :---: | :---: | :---: |
| **Modes `1–64`** *(Core)* | **`0.720`** | `0.739` | `0.157` | `4.6×` |
| **Modes `65–288`** *(Mid-Rank Graft Zone)* | **`0.585`** | **`0.629`** | `0.068` | **`9.3×`** |
| **Modes `289–384`** | `0.386` | `0.427` | `0.044` | `8.8×` |
| **Modes `385–512`** *(Hard-Sliced Tail)* | `0.215` | — | `0.007` | **`30.7×`** |

Two practical donor-selection rules came directly out of this sweep:
1. **`LFM3-1.7B-Base` bridges the tokenizer cleanly:** It aligns at `0.522–0.536` on Modes `65–288` with every 30B base donor, sharing the exact 30B base manifold.
2. **Stick to Base donors for Step-0 pretraining grafts:** Instruction-tuned `Gemma-4-26B-A4B-it` aligned substantially lower (`0.313–0.405`), so the 1B production compiler grafts strictly from the four Base donors (`LFM3-1.7B-Base`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `Nemotron-Labs-Cascade-3-30B-A3B`) at cutoff **`R = 288`**.

---

## 3. Verified Stage-0 Compilation Receipt (`4 Donors → 1.25B Target`)

Full telemetry in [`results/step0_graft_metadata.json`](results/step0_graft_metadata.json):

| Field | Verified Value |
| :--- | :--- |
| **Target Architecture** | `MSA2LM` (`16L, d=2048, 16:4 GQA, d_mlp=5632, rope_base=1M, 128K LFM3 vocab`) |
| **Donors (4 Base Models)** | `LFM3-1.7B-Base`, `Qwen3.8-27B`, `Muse-Glimmer-1.5-30B`, `Cascade-3-30B-A3B` |
| **Fit-Wide → Target Spine Rank** | `R_fit = 512` → **`Rank = 288`** (`14%` spine, `86%` free complement, `1` ballast rail) |
| **Held-Out Shared Variance** | **`75.76%`** (`val ceiling NLL = 6.076`, `PPL = 435.4`, `gain = 0.861`) |
| **Step-0 Held-Out Val NLL (`FP32` / `BF16`)** | **`8.9563` / `8.9441`** (exact `FP32`/`BF16` parity, stable at Step 0) |
| **Per-Layer Rank-288 `val_cos` (`L0 → L15`)** | `0.853 → 0.611 → 0.496 → 0.630` |
| **Wall-Clock Compilation Time** | **`282.2 s` (`4.7 min`)** on `1× GPU` |

---

## 4. Controlled Proof: Pure Multiplicative Sample Efficiency

<p align="center">
  <img src="assets/fig2_small_model_proof.png" alt="Controlled MSA2-150M Multiplicative Speedup and Causal Knockout Proof" width="100%" />
</p>

Before scaling to 1B, we tested Step-0 grafting on a controlled `MSA2-150M` gate (`12L, d=1024, 151M` non-embedding params, `1.5B` FineWeb-Edu tokens, identical seed and data order; receipts in [`results/small_model_gate_analysis.json`](results/small_model_gate_analysis.json)):

- **Closed-Form Compilation Basin:** On a freshly initialized `12L` `744M` `MSA2` model, compiling a Rank-64 graft drops held-out perplexity from `75,669.7 → 264.9` before Step 1 — surpassing `350` steps of random-init AdamW (`422.9`).
- **Pure Multiplicative Rank-Scaling Law:** Fitting $D_{\text{eff}}(D) = \gamma D + D_0$ across `0.5 → 8.9 tok/param` yields $D_0 \approx 0.005\text{M}$ (`95% CI [0, 7.7M]`) and a flat multiplicative efficiency gain $\gamma(R) \approx 1 + 0.0177 R^{0.65}$:
  - **`Graft-R96`:** **`1.344×`** (`[1.324, 1.365]`, saving `358.1M` tokens).
  - **`Graft-R160`:** **`1.479×`** (`[1.439, 1.499]`, saving **`424.5M` tokens**; OOD PPL `113.4 → 90.0`, `2.66×` iso-loss), cleanly beating an `Emb+Head Only` control (`1.281×`, `SpineCos = 0.020`).
  - **`Graft-R160 + Rail-Safe NorMuon`:** Compounds to **`1.97×–2.15×`** iso-loss efficiency, beating random's `1.5B`-token BPB (`0.9565`) in `831M` tokens (`0.9513`).
- **Permanent Causal Integration (Dual-Organ Knockout):** After `1.5B` unmasked training tokens, deleting the grafted `[0:160)` spine triggers a **`46.1×`** PPL collapse (`21.4 → 987.2` vs. `1.07×` on random scratch), while deleting the `84.3%` free complement leaves the standalone spine at **`52.9` PPL** (`59×` better than random's `3,127.6`).

---

## 5. Quick Start

### Install
```bash
git clone https://github.com/danveloper/stage0-spectral-graft.git
cd stage0-spectral-graft

# Core PyTorch/NumPy/SciPy library + offline dry-run & unit tests
pip install -e .

# With Hugging Face donor capture support
pip install -e ".[hf]"
```

### Fast Offline Verification (CPU, ~2 seconds)
```bash
# Run offline synthetic 2-donor Fit-Wide Procrustes + Step-0 compile check
python3 scripts/compile_stage0.py --dry-run-local

# Run unit tests
pytest -q
```

### Full 4-Donor 30B Step-0 Compile & Spectral Audit (`1× H100/B200/B300`)
```bash
# 1. Run cross-model centered Procrustes audit (Modes 1..512)
python3 scripts/analyze_cross_model_tug.py \
  --out-json results/frontier_30b_spectral_results.json \
  --purge-hf-cache

# 2. Compile a Step-0 Rank-288 MSA2-1B checkpoint (4.7 min, outputs .safetensors + .json)
python3 scripts/compile_stage0.py \
  --r-fit 512 \
  --rank 288 \
  --out checkpoints/step0_rank288_1b.safetensors
```

### Python API
```python
import torch
from stage0_graft import PRESETS, build_fitwide_consensus, compile_stage0_model

cfg = PRESETS["mini"]
cons = build_fitwide_consensus(
    donor_keys=["donorA", "donorB"],
    data=donor_pca_bundles,       # Z_pca, emb_pca, H_last_svd_u, head_last_svd
    t_ids_list=token_sequences,
    n_layers=cfg.n_layers,
    r_fit=96,
    rank=64,
    device=torch.device("cpu"),
)
model, layer_metrics = compile_stage0_model(cfg, cons, token_sequences, rank=64, device=torch.device("cpu"))
```

---

## 6. Repository Layout

```text
stage0-spectral-graft/
├── stage0_graft/
│   ├── __init__.py       # Public API
│   ├── anchors.py        # 132 balanced multilingual + <think> + reasoning anchors
│   ├── model.py          # Clean pure-PyTorch MSA2LM target model (CPU / MPS / CUDA)
│   ├── procrustes.py     # Sink-free centering, PCA compression, Fit-Wide GPA & gain calibration
│   └── compiler.py       # Closed-form layer-by-layer Step-0 compiler & donor capture
├── scripts/
│   ├── analyze_cross_model_tug.py   # CLI: 27B–30B + 1.7B + null Procrustes spectral audit
│   └── compile_stage0.py            # CLI: Step-0 Rank-288 compiler + --dry-run-local check
├── results/
│   ├── frontier_30b_spectral_results.json  # Verified 27B–30B Modes 1..512 matrices
│   ├── step0_graft_metadata.json           # Verified 4-donor 1.25B Step-0 compile receipt
│   └── small_model_gate_analysis.json      # Verified MSA2-150M multiplicative speedup data
├── assets/
│   ├── fig1_cross_model_tug.png            # Cross-model tug discovery (2019–2026 & 30B)
│   └── fig2_small_model_proof.png          # 150M multiplicative law & causal knockout
├── tests/
│   └── test_stage0_graft.py                # Fast CPU unit tests
├── pyproject.toml
└── LICENSE                                 # WTFPL
```

---

## Related Work

- **[`high-mode-spectral-writes`](https://github.com/danveloper/high-mode-spectral-writes):** Rigid orthogonal rotation into flat functional capability bands and targeted high-mode weight writes.

## License

[WTFPL](LICENSE) — Do What The Fuck You Want To Public License.
