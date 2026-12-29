# ViT defense (Li et al., IEEE S&P 2025) on RML2016.10a

Reimplementation from the paper text; the authors' repo contains data loaders only.
Results: `results/comparison.md`.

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

Model weights (`checkpoints/*.pt`) are not in git; training logs (`checkpoints/*.csv`) are.

## Differences from the paper

- d = 64, 8 layers and one token per sample are inferred from the parameter and FLOP counts in
  Table 3 (417.6K parameters here, 419.0K in the paper). Heads (4), dropout (0.1), mean
  pooling and RMS input scaling are my choices.
- AdamW (lr 1e-3) instead of SGD (lr 0.04): SGD reached 52.9% validation accuracy.
- Random phase rotation in training: 61.1% vs 59.7% validation accuracy without it.
- Noise energy comes from the SNR label, as RML2016.10a has no noise recordings.
- AT runs 40 epochs from the step-1 weights; the paper does not give the number.
- Split: seed 2022, 60/20/20, same as the pretrained AWN.
