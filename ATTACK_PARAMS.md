# Attack Parameters Reference

This document records every attack parameter used in the paper's main defense comparison experiment
(`inference/2016.10a_165/result/defense_compare/`).

---

## Normalization Mode

All attacks in `defense_compare` use **minmax** normalization, regardless of `cfg.ta_box`.
`defense_compare.py` hardcodes `iq_to_ta_input_minmax()` (line 494).

> **Note**: The run log reports `ta_box: unit` (argparse default was never overridden),
> but the actual call path always uses minmax. These two are inconsistent.

### Available `ta_box` Modes

| Mode | Formula | Argparse | Description |
|------|---------|----------|-------------|
| `unit` | `x01 = (x + 1) / 2` | ✓ (default) | Linear map, assumes IQ ∈ [−1, 1] |
| `minmax` | `x01 = (x − min) / (max − min)` per sample | ✓ | Per-sample stretch to [0, 1] |
| `paper` | `x01 = (x + 0.02) / 0.04` | ✗ (code only) | Fixed map, assumes IQ ∈ [−0.02, 0.02] |

### Effective Perturbation Size at `eps = 0.03`

| Mode | Actual IQ-scale delta | Remark |
|------|-----------------------|--------|
| `unit` | ~0.06 | eps lives in [−1, 1] space, ×2 to IQ |
| `minmax` | ~0.0012 | eps × (max−min); typical IQ range ≈ 0.04 |
| `paper` | ~0.0012 | eps × 0.04 |

---

## Per-Attack Parameters

### FGSM

| Parameter | Value |
|-----------|-------|
| `eps` | **0.03** (minmax) |
| step size | single step (no iteration) |

### PGD

| Parameter | Value |
|-----------|-------|
| `eps` | **0.03** (minmax) |
| `alpha` (step size) | `eps / 4 = 0.0075` |
| `steps` | **10** |

> PGD with 10 steps is relatively weak. Standard papers use 40–100 steps.

### CW (L2)

| Parameter | Value |
|-----------|-------|
| `c` | **1.0** |
| `kappa` | **1.0** |
| `steps` | **100** |
| `lr` | **0.001** |
| norm | L2 |

### EADL1 (Elastic-Net, L1 mode)

| Parameter | Value |
|-----------|-------|
| `kappa` | **1.0** |
| `lr` | **0.01** |
| `max_iterations` | **200** |
| `binary_search_steps` | **9** |
| `initial_const` | **1.0** |
| `beta` | **0.001** |
| norm | L1 |

### EADEN (Elastic-Net, EN mode)

Same as EADL1; only the loss combination differs (L1 + L2 elastic-net term).

| Parameter | Value |
|-----------|-------|
| `kappa` | **1.0** |
| `lr` | **0.01** |
| `max_iterations` | **200** |
| `binary_search_steps` | **9** |
| `initial_const` | **1.0** |
| `beta` | **0.001** |
| norm | Elastic-Net (L1 + L2) |

---

## Evaluation Setup

| Setting | Value |
|---------|-------|
| Dataset | RML2016.10a |
| SNR range | 0 to 18 dB (step 2, 10 points) |
| Samples per (SNR, modulation) cell | 200 |
| Total test samples per SNR | 2 200 (11 mods × 200) |
| Weighted average | weighted by `n_samples` per SNR |
| Attack library | `torchattacks` |
| Checkpoint | `./checkpoint/2016.10a_AWN.pkl` |

---

## Budget Curve Parameter Sweeps

The `generate_budget_curves()` function sweeps these values to produce perturbation-budget figures.

### Linf sweep (FGSM, PGD)

```
eps ∈ [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
```

### Optimization c sweep (CW, EADL1, EADEN)

```
c ∈ [0.01, 0.10, 1.0, 10.0]
```

---

## Defense Baselines

| Defense | Key Parameters |
|---------|---------------|
| `no_defense` | — |
| `adaptive_k_v2_snr` | SNR-aware adaptive Top-K + wideband routing |
| `adaptive_k` | Fixed adaptive Top-K |
| `spectral_gated` | Top-K = 20 |
| `kalman` | `process_noise=1e-4`, `meas_noise=0.01` |
| `wiener` | `noise=0.01`, `filter_len=5` |
| `savitzky_golay` | `window_length=11`, `polyorder=3` |
| `gaussian` | `sigma=1.0` |
| `fir` | `cutoff=0.1`, `numtaps=31` |
| `rand_smooth` | `k=20`, `sigma=0.01` |

---

## Weighted-Average Accuracy Summary

Results from `inference/2016.10a_165/result/defense_compare/defense_compare.csv`.

| Defense | CW | EADL1 | EADEN | FGSM | PGD |
|---------|-----|-------|-------|------|-----|
| no_defense | 35.4% | 6.6% | 3.4% | 48.1% | 32.6% |
| **adaptive_k_v2_snr** | **71.3%** | **70.8%** | **67.5%** | **52.0%** | **43.4%** |
| adaptive_k | 66.6% | 66.2% | 62.2% | 52.2% | 41.8% |
| spectral_gated | 68.7% | 70.2% | 63.6% | 48.5% | 34.9% |
| kalman | 65.2% | 62.3% | 60.2% | 46.8% | 36.8% |
| wiener | 61.6% | 59.1% | 57.5% | 45.6% | 35.3% |
| savitzky_golay | 60.3% | 56.7% | 55.7% | 45.6% | 37.6% |
| gaussian | 60.3% | 57.7% | 53.7% | 46.0% | 34.0% |
| fir | 62.0% | 57.9% | 57.0% | 46.4% | 38.8% |
| rand_smooth | 32.1% | 31.6% | 31.6% | 30.6% | 29.9% |

**Key observation**: adaptive advantage over best classical filter (Kalman) is +6–9 pp for
optimization-based attacks (CW, EAD), but only +2–5 pp for gradient-sign attacks (FGSM, PGD).
The larger advantage for CW/EAD reflects their spectrally concentrated perturbations, which
FFT Top-K is specifically suited to remove.
