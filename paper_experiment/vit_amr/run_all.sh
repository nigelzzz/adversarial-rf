#!/usr/bin/env bash
# Step 1 (AdamW) -> choose on validation accuracy -> step 2 -> white-box evaluation.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
OPT=(--opt adamw --lr 1e-3 --wd 0.05)
train() { python train.py "$@" >/dev/null 2>"checkpoints/run_$RANDOM.err"; }
score() { grep -oP 'best score \K[0-9.]+' "checkpoints/$1.log"; }
wait_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }

# Starts are staggered because loading the dataset has a high RAM peak
train --mode st "${OPT[@]}" --warmup 2 --rotate --name vit_st_rot & a=$!; sleep 15
train --mode st "${OPT[@]}" --warmup 2 --name vit_st_norot & b=$!; sleep 15
train --mode st "${OPT[@]}" --warmup 2 --rotate --no_feature --name vit_st_raw_rot & c=$!
wait_all $a $b $c

r=$(score vit_st_rot); n=$(score vit_st_norot)
echo "step 1 val: rot=$r norot=$n raw_rot=$(score vit_st_raw_rot)"
if awk -v r="$r" -v n="$n" 'BEGIN{exit !(r >= n)}'; then st=vit_st_rot; aug=(--rotate); s=$r
else st=vit_st_norot; aug=(); s=$n; fi
awk -v s="$s" 'BEGIN{exit !(s >= 0.59)}' || { echo "step 1 too weak ($s); stop"; exit 1; }
cp "checkpoints/$st.pt" checkpoints/vit_st.pt
echo "step 2 starts from $st"

AT=(--mode at "${OPT[@]}" --warmup 1 --epochs 40 "${aug[@]}")
train "${AT[@]}" --init checkpoints/vit_st.pt --name vit_at_noise & a=$!; sleep 15
train "${AT[@]}" --init checkpoints/vit_st.pt --budget minmax --name vit_at_fixed & b=$!; sleep 15
train --mode at --opt adamw --lr 1e-3 --wd 0 --epochs 40 "${aug[@]}" \
  --init ../../checkpoint/2016.10a_AWN.pkl --budget minmax --name awn_at_fixed & c=$!
wait_all $a $b $c
echo "step 2 done"; tail -qn 1 checkpoints/{vit_at_noise,vit_at_fixed,awn_at_fixed}.log

for m in awn awn_at_noise awn_at_fixed vit_st vit_at_noise vit_at_fixed; do
  ck="checkpoints/$m.pt"; [ "$m" = awn ] && ck=../../checkpoint/2016.10a_AWN.pkl
  echo "$ck $m _main --attacks clean,fgsm,pgd,cw,pgd20_fixed,pgd20_noise"
  echo "$ck $m _sub --attacks clean,apgd_fixed,apgd_noise,eadl1,eaden --per_cell 50"
  echo "$ck $m _allsnr --attacks clean,pgd20_noise --snr_min -20 --per_cell 100"
done | xargs -P 2 -L 1 bash -c 'python evaluate.py --ckpt "$0" --name "$1" --tag "$2" "${@:3}" \
  >/dev/null 2>"checkpoints/eval_$1$2.err" || { echo "FAILED $1$2"; exit 1; }' || rc=1
python summarize.py
exit ${rc:-0}
