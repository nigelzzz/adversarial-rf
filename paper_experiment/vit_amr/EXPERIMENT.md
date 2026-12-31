# ViT AMR experiment: step by step

How to reproduce `results/comparison.md` from a fresh clone: environment, data, training, adversarial
training, white-box evaluation, tables. Section 4 evaluates the committed weights and skips training.

Times were measured on one RTX 5060 Ti (16 GB). Training runs used three jobs in parallel and
evaluation runs used two, so one job alone runs a little faster.

## 0. Layout

All commands below run from `paper_experiment/vit_amr/`, unless they say otherwise. The scripts add
the repository root to `sys.path` and read `./data`, `./config` and `./checkpoint` relative to it.

| path (from repo root) | content | in git |
|---|---|---|
| `data/RML2016.10a_dict.pkl` | dataset | no, download it (section 2) |
| `checkpoint/2016.10a_AWN.pkl` | pretrained AWN, "AWN" column and init of AWN AT | yes |
| `paper_experiment/vit_amr/checkpoints/*.pt` | ViT and AWN-AT weights (README, "Weights") | yes |
| `paper_experiment/vit_amr/checkpoints/*.csv` | per-epoch training logs | yes |
| `paper_experiment/vit_amr/results/*.csv`, `comparison.md` | evaluation results | yes |

## 1. Environment

- Linux, Python 3.10 (3.9 or newer: `train.py` uses `argparse.BooleanOptionalAction`).
- PyTorch 2.x with CUDA. Tested: torch 2.11.0+cu128, torchattacks 3.5.1, numpy 1.26 and 2.x,
  pandas 2.3. RTX 50xx (sm_120) needs a cu128 build; an older build fails on every GPU kernel.
- `train.py` uses `torch.compile` (needs a C compiler; triton comes with the CUDA wheel). Add
  `--no-compile` if it fails.

```bash
git clone -b fpga https://github.com/nigelzzz/adversarial-rf
cd adversarial-rf
python3 -m venv venv && . venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

On CPU, everything runs, but CW, EAD and the ViT attacks are roughly 10-50x slower.

## 2. Data: RML2016.10a

- Source: DeepSig, <https://www.deepsig.ai/datasets/> ("RML2016.10a", archive
  `RML2016.10a.tar.bz2`). A Kaggle mirror is `radioml2016-deepsigcom.zip`, which holds the same file.
- File: `RML2016.10a_dict.pkl`, 640,919,653 bytes, md5 `61bf35ac7f0b7d8843613453447ea290`.
- Location: `data/RML2016.10a_dict.pkl` in the repository root (`data_loader/data_loader.py`
  reads `./data/RML2016.10a_dict.pkl`).

```bash
# from the repo root
mkdir -p data
tar -xjf /path/to/RML2016.10a.tar.bz2 -C data      # or: unzip radioml2016-deepsigcom.zip -d data
md5sum data/RML2016.10a_dict.pkl                    # 61bf35ac7f0b7d8843613453447ea290
cd paper_experiment/vit_amr
```

Split: seed 2022, 60/20/20, 220,000 bursts → 132,000 train, 44,000 val, 44,000 test.
`common.load_split` replays the split of `main.py` and checks it, so the test set does not contain
any burst that the pretrained AWN was trained on. Every script prints this when it starts:

```
Signals.shape: [220000, 2, 128]
Signal_train.shape: [132000, 2, 128]
Signal_val.shape: [44000, 2, 128]
Signal_test.shape: [44000, 2, 128]
```

Loading takes about 5-15 s and up to about 6 GB of RAM per process.

## 3. Training (optional: section 4 uses the committed weights)

`train.py --name X` writes `checkpoints/X.pt`, `X.csv`, `X.log`. **A committed name overwrites the
committed weights.** Use a new name (for example `my_vit_st`) unless you want to replace them.

### 3.1 Pretrained AWN (from scratch)

The "AWN" column uses `checkpoint/2016.10a_AWN.pkl`, which comes from the repository's own
training (seed 2022, same split). To retrain it, from the repository root:

```bash
python main.py --mode train --dataset 2016.10a      # writes training/2016.10a_<n>/models/2016.10a_AWN.pkl
```

It runs up to 100 epochs with early stopping (`config/2016.10a.yml`); the time was not measured
here. Expected clean test accuracy at SNR 0..18 dB: 91.1% (`results/awn_main.csv`). Copy the result
to `checkpoint/2016.10a_AWN.pkl` to use it below.

### 3.2 ViT, step 1: standard training

```bash
python train.py --mode st --opt adamw --lr 1e-3 --wd 0.05 --warmup 2 --rotate --name vit_st_rot
python train.py --mode st --opt adamw --lr 1e-3 --wd 0.05 --warmup 2 --name vit_st_norot
python train.py --mode st --opt adamw --lr 1e-3 --wd 0.05 --warmup 2 --rotate --no_feature \
  --name vit_st_raw_rot
cp checkpoints/vit_st_rot.pt checkpoints/vit_st.pt   # the best validation run is the ViT model
```

- 100 epochs, about 27 s/epoch, about 46 min per run.
- The log prints `vit: 417611 parameters` (403243 with `--no_feature`), then one line per epoch.
- Expected best validation accuracy (all SNRs, from `checkpoints/*.csv`):

| run | best val_clean | epoch |
|---|---:|---:|
| `vit_st_rot` | 0.6112 | 90 |
| `vit_st_norot` | 0.5972 | 47 |
| `vit_st_raw_rot` | 0.6098 | 63 |

The paper's optimizer (SGD, lr 0.04, the `train.py` defaults) reaches only 0.529 (`sgd_vit_st.csv`).

### 3.3 Step 2: adversarial training (noise-adaptive and fixed budget)

PGD-10, alpha 0.36, adversarial loss only. `--budget noise` (default) is the paper's noise-adaptive
budget; `--budget minmax` is a fixed 0.03 of the burst range at every SNR. The best epoch is chosen
on robust validation accuracy (PGD-10 on 1/8 of the validation set).

```bash
# ViT, from vit_st
python train.py --mode at --opt adamw --lr 1e-3 --wd 0.05 --warmup 1 --epochs 40 --rotate \
  --init checkpoints/vit_st.pt --name vit_at_noise
python train.py --mode at --opt adamw --lr 1e-3 --wd 0.05 --warmup 1 --epochs 40 --rotate \
  --init checkpoints/vit_st.pt --budget minmax --name vit_at_fixed
# AWN, from the pretrained AWN
python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 \
  --init ../../checkpoint/2016.10a_AWN.pkl --name awn_at_noise
python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 --rotate \
  --init ../../checkpoint/2016.10a_AWN.pkl --name awn_at_noise_rot
python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 --rotate \
  --init ../../checkpoint/2016.10a_AWN.pkl --budget minmax --name awn_at_fixed
```

| run | time per epoch | total (40 epochs) | best val_robust | val_clean at that epoch | epoch |
|---|---:|---:|---:|---:|---:|
| `vit_at_noise` | ~205 s | ~2 h 20 min | 0.2700 | 0.4575 | 19 |
| `vit_at_fixed` | ~205 s | ~2 h 20 min | 0.4818 | 0.5450 | 40 |
| `awn_at_noise` | ~44 s | ~29 min | 0.2318 | 0.4304 | 26 |
| `awn_at_noise_rot` | ~19 s | ~13 min | 0.2329 | 0.4182 | 12 |
| `awn_at_fixed` | ~33 s | ~22 min | 0.4633 | 0.5402 | 37 |

The last log line is `best score <val_robust>; saved .../checkpoints/<name>.pt`.

`run_all.sh` runs 3.2 and 3.3 (except `awn_at_noise`), then sections 5 and 6; `run_control.sh` runs
`awn_at_noise_rot` and its evaluation. Both use the committed names and overwrite the committed
files.

### 3.4 Smoke test (about 3.5 min)

Checks the whole training path with a few batches and does not touch the committed weights:

```bash
python train.py --mode st --opt adamw --lr 1e-3 --wd 0.05 --rotate --epochs 1 --max_batches 20 \
  --name smoke_vit_st
python train.py --mode at --opt adamw --lr 1e-3 --wd 0.05 --rotate --epochs 1 --max_batches 5 \
  --init checkpoints/smoke_vit_st.pt --name smoke_vit_at
python train.py --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 1 --max_batches 5 \
  --init ../../checkpoint/2016.10a_AWN.pkl --name smoke_awn_at
rm checkpoints/smoke_*
```

Each run ends with `best score ...; saved .../checkpoints/smoke_*.pt`. The accuracy is low after 20
batches; this only checks that the pipeline runs. Measured in a fresh clone: `vit: 417611 parameters`,
`awn: 124043 parameters`, one `epoch 1 ...` line and one `best score` line per run. Most of the time
goes to `torch.compile` and to loading the data three times.

## 4. Evaluate the committed weights (no training)

`evaluate.py` crafts every attack on the model it evaluates (white box), then classifies each
adversarial batch twice: directly (`none`) and after Adaptive-K v2 (`akv2`, not adapted to by the
attack). It prints one line per attack and writes `<out_dir>/<name><tag>.csv`.

`--out_dir` defaults to `results`, which holds the committed results. Use another folder to check
the numbers without overwriting them.

### 4.1 Quick check: clean and PGD (about 4 min)

```bash
for m in vit_st vit_at_noise vit_at_fixed awn_at_noise awn_at_noise_rot awn_at_fixed; do
  python evaluate.py --ckpt checkpoints/$m.pt --attacks clean,pgd --out_dir results_check
done
python evaluate.py --ckpt ../../checkpoint/2016.10a_AWN.pkl --name awn --attacks clean,pgd \
  --out_dir results_check
```

Each model prints, for example:

```
vit_st clean: none 89.99  akv2 89.33 (6s, n=22000)
vit_st pgd: none 44.81  akv2 47.25 (48s, n=22000)
```

Expected values (`none` / `akv2`, %, SNR 0..18 dB, n = 22000), from `comparison.md`:

| model | clean | PGD |
|---|---|---|
| `awn` | 91.1 / 89.8 | 32.6 / 43.6 |
| `vit_st` | 90.0 / 89.3 | 44.8 / 47.3 |
| `vit_at_noise` | 75.8 / 76.3 | 67.3 / 69.1 |
| `vit_at_fixed` | 84.1 / 84.2 | 79.4 / 78.8 |
| `awn_at_noise` | 69.7 / 70.6 | 59.5 / 62.4 |
| `awn_at_noise_rot` | 69.8 / 70.6 | 56.4 / 61.0 |
| `awn_at_fixed` | 82.7 / 82.6 | 77.1 / 76.6 |

In a fresh clone (torch 2.11.0+cu128, RTX 5060 Ti) all 14 values matched, and every
(attack, defense, SNR, modulation) count in `results_check/*.csv` was identical to
`results/*_main.csv`. On another GPU or torch version, attacked accuracy can differ by about
0.1 pp; clean accuracy should not.

## 5. Full white-box evaluation (CW, PGD, APGD, EAD, Adaptive-K v2)

Three runs per model; together they give the three sections of `comparison.md`.

```bash
# m = checkpoint name; for the plain AWN use --ckpt ../../checkpoint/2016.10a_AWN.pkl --name awn
python evaluate.py --ckpt checkpoints/$m.pt --tag _main \
  --attacks clean,fgsm,pgd,cw,pgd20_fixed,pgd20_noise                     # n = 22000
python evaluate.py --ckpt checkpoints/$m.pt --tag _sub --per_cell 50 \
  --attacks clean,apgd_fixed,apgd_noise,eadl1,eaden                       # n = 5500
python evaluate.py --ckpt checkpoints/$m.pt --tag _allsnr --snr_min -20 --per_cell 100 \
  --attacks clean,pgd20_noise                                             # n = 22000, all SNRs
```

Attacks: `fgsm`, `pgd`, `cw`, `eadl1`, `eaden` are the repository's `defense_compare` attacks
(torchattacks, minmax box, eps 0.03, CW c=1 kappa=1 100 steps, EAD 100 iterations with 9
binary-search steps). `pgd20_fixed` / `pgd20_noise` are PGD-20 with the fixed and the
noise-adaptive budget; `apgd_*` is the worst case over APGD-CE and targeted APGD.

Measured time per run:

| model | `_main` | `_sub` | `_allsnr` | largest part |
|---|---:|---:|---:|---|
| AWN models | ~75 s | ~3 min | ~12 s | CW ~47 s, EAD ~50-95 s |
| ViT models | ~17-18 min | ~23-37 min | ~2.6 min | CW ~11 min, EAD ~6-15 min each |

All 7 models, two runs in parallel: about 1 h 45 min.

## 6. Tables: `comparison.md`

```bash
python summarize.py                 # reads results/*.csv, writes results/comparison.md
python summarize.py results_check   # same for another folder
```

It needs `<model><tag>.csv` for `awn`, `vit_st`, `awn_at_noise`, `awn_at_noise_rot`,
`vit_at_noise`, `awn_at_fixed`, `vit_at_fixed` and the tags `_main`, `_sub`, `_allsnr`. A missing
file is listed as `**Missing in ...**` and its column is left out. With the committed CSVs, the
output is identical to the committed `results/comparison.md` (check with `git diff results/`).

## 7. What you need to provide

- `data/RML2016.10a_dict.pkl` (section 2). It is not in git because of its size and licence.
- An NVIDIA GPU with a CUDA build of PyTorch, for the times above.
- Disk: about 0.7 GB for the data and 0.65 GB for the clone.
