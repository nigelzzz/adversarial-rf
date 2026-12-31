# ViT defense (Li et al., IEEE S&P 2025) on RML2016.10a

Reimplementation from the paper text; the authors' repo contains data loaders only.
Results: `results/comparison.md`.

**Step-by-step instructions (environment, data, training, evaluation, expected numbers and times):
[EXPERIMENT.md](EXPERIMENT.md).** It also shows how to evaluate the committed weights without
training.

| file | content |
|---|---|
| `model.py` | time/frequency features (Eq. 1-6), Conv1D embedding (7-9), adaptive PE (10-12), encoder |
| `noise_adaptive.py` | noise-adaptive budget (Eq. 17-19), PGD (14), APGD |
| `train.py` | step 1 standard training, step 2 adversarial training |
| `evaluate.py`, `summarize.py` | matched white-box evaluation, tables |
| `run_all.sh` | whole pipeline (needs `checkpoints/awn_at_noise.pt`, command below) |
| `run_control.sh` | control: AWN noise-adaptive AT with the same phase rotation as ViT (`awn_at_noise_rot`) |

    python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 \
      --init ../../checkpoint/2016.10a_AWN.pkl --name awn_at_noise
    bash run_all.sh
    bash run_control.sh

Training logs (`checkpoints/*.csv`) and the final weights below are in git. Pilot and SGD runs
(`pilot_*.pt`, `sgd_*.pt`) and `*.log` / `*.err` are not.

## Weights

Load with `common.load_model(path)`: a dict with `arch`, `model_kw`, `state_dict`, `epoch`, `args`.
All take `[batch, 2, 128]` IQ and return 11-class logits (AWN returns `(logit, regu)`).

| file | model | training | use |
|---|---|---|---|
| `vit_st.pt` | ViT, 417.6K params | step 1 standard training (copy of `vit_st_rot.pt`, chosen by `run_all.sh`) | "ViT" column; init of step 2 |
| `vit_st_rot.pt` | ViT | step 1, phase rotation | step-1 candidate |
| `vit_st_norot.pt` | ViT | step 1, no rotation | ablation: rotation |
| `vit_st_raw_rot.pt` | ViT without time/frequency features, 403.2K | step 1, rotation | ablation: features |
| `vit_at_noise.pt` | ViT | step 2 AT, noise-adaptive budget | "ViT + AT noise" |
| `vit_at_fixed.pt` | ViT | step 2 AT, fixed (min-max) budget | "ViT + AT fixed" |
| `awn_at_noise.pt` | AWN, 124.0K | AT from `2016.10a_AWN.pkl`, noise-adaptive, no rotation | "AWN + AT noise (no rot)" |
| `awn_at_noise_rot.pt` | AWN | same, with rotation (`run_control.sh`) | "AWN + AT noise (rot)" |
| `awn_at_fixed.pt` | AWN | AT, fixed budget, rotation | "AWN + AT fixed" |

The plain AWN column uses the repo's `checkpoint/2016.10a_AWN.pkl`.

## Differences from the paper

- d = 64, 8 layers and one token per sample are inferred from the parameter and FLOP counts in
  Table 3 (417.6K parameters here, 419.0K in the paper). Heads (4), dropout (0.1), mean
  pooling and RMS input scaling are my choices.
- AdamW (lr 1e-3) instead of SGD (lr 0.04): SGD reached 52.9% validation accuracy.
- Random phase rotation in training: 61.1% vs 59.7% validation accuracy without it.
- Noise energy comes from the SNR label, as RML2016.10a has no noise recordings.
- AT runs 40 epochs from the step-1 weights; the paper does not give the number.
- Split: seed 2022, 60/20/20, same as the pretrained AWN.
