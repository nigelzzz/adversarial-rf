#!/usr/bin/env bash
# AWN noise-adaptive AT with the same phase augmentation as the ViT.
set -euo pipefail
cd "$(dirname "$0")"
m=awn_at_noise_rot
python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 --rotate \
  --init ../../checkpoint/2016.10a_AWN.pkl --name $m >/dev/null 2>checkpoints/$m.err
python evaluate.py --ckpt checkpoints/$m.pt --tag _main >/dev/null 2>&1 & a=$!
python evaluate.py --ckpt checkpoints/$m.pt --tag _sub --per_cell 50 \
  --attacks clean,apgd_fixed,apgd_noise,eadl1,eaden >/dev/null 2>&1 & b=$!
wait $a; wait $b
python evaluate.py --ckpt checkpoints/$m.pt --tag _allsnr --per_cell 100 --snr_min -20 \
  --attacks clean,pgd20_noise >/dev/null 2>&1
python summarize.py
