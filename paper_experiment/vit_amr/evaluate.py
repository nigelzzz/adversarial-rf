"""
White-box robustness on the seed-2022 test split. Attacks are always crafted on the model
under evaluation (matched protocol), never transferred from another model.

  python evaluate.py --ckpt checkpoints/vit_at_noise.pt
  python evaluate.py --ckpt ../../checkpoint/2016.10a_AWN.pkl --name awn
  python evaluate.py --ckpt checkpoints/vit_st.pt --attacks eadl1,eaden --per_cell 50

Attacks
  clean, fgsm, pgd, cw, eadl1, eaden   the repo's defense_compare attacks and parameters
  pgd20_fixed    PGD-20, eps = 0.03 of the burst range (no [0,1] box, unlike `pgd`)
  pgd20_noise    PGD-20, noise-adaptive eps (the paper's threat model)
  apgd_fixed, apgd_noise   worst case over APGD-CE and targeted APGD, the two strongest
                 parts of AutoAttack. FAB and Square are not run, so this is not the full
                 AutoAttack.
Each adversarial batch is classified directly (none) and after Adaptive-K v2 (akv2). The
attacks do not adapt to Adaptive-K v2.
"""

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from common import DEVICE, HERE, get_logger, load_model, load_split
import util.defense_compare as dc
from util.adv_attack import Model01Wrapper, iq_to_ta_input_minmax, ta_output_to_iq_minmax
from noise_adaptive import apgd_worst_case, minmax_eps, noise_adaptive_eps, pgd
from util.utils import fix_seed

# Same values as main.py / frs_compare.py
CFG = SimpleNamespace(attack_eps=0.03, cw_c=1.0, cw_kappa=1.0, cw_steps=100, cw_lr=1e-3,
                      ead_kappa=0, ead_lr=0.01, ead_max_iterations=100,
                      ead_binary_search_steps=9, ead_initial_const=0.001, ead_beta=0.001,
                      device=DEVICE)
REPO_ATTACKS = ('fgsm', 'pgd', 'cw', 'eadl1', 'eaden')
ALL = ('clean',) + REPO_ATTACKS + ('pgd20_fixed', 'pgd20_noise', 'apgd_fixed', 'apgd_noise')


def craft(name, model, x, y, snr):
    if name == 'clean':
        return x
    if name in REPO_ATTACKS:
        wrap = Model01Wrapper(model)
        x01, a, b = iq_to_ta_input_minmax(x)
        wrap.set_minmax(a, b)
        return ta_output_to_iq_minmax(dc.create_attack(name, wrap, CFG)(x01, y), a, b).detach()
    eps = noise_adaptive_eps(x, snr) if name.endswith('noise') else minmax_eps(x)
    if name.startswith('pgd20'):
        return pgd(model, x, y, eps, steps=20, alpha=0.125)
    return apgd_worst_case(model, x, y, eps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, help='Relative to this folder or absolute')
    p.add_argument('--name', help='Output name (default: checkpoint file name)')
    p.add_argument('--attacks', default='clean,fgsm,pgd,cw,pgd20_fixed,pgd20_noise')
    p.add_argument('--snr_min', type=int, default=0, help='-20 for the full range')
    p.add_argument('--per_cell', type=int, default=200, help='Per (SNR, modulation); max 200')
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--tag', default='', help='Suffix of the output file, for parallel runs')
    p.add_argument('--out_dir', default='results',
                   help='Output folder, relative to this folder or absolute (default: results)')
    args = p.parse_args()
    attacks = args.attacks.split(',')
    if set(attacks) - set(ALL):
        p.error(f'unknown attacks: {set(attacks) - set(ALL)}')
    path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(HERE, args.ckpt)
    name = args.name or os.path.splitext(os.path.basename(path))[0]
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(HERE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger()
    x_all, y_all, snr_all = load_split(logger)['test']
    model = load_model(path)
    for q in model.parameters():
        q.requires_grad_(False)

    sel = np.concatenate([
        np.where((snr_all.numpy() == s) & (y_all.numpy() == c))[0][:args.per_cell]
        for s in range(args.snr_min, 20, 2) for c in range(11)])
    # Interleave cells so that every batch mixes modulations and SNRs
    sel = sel[np.random.default_rng(0).permutation(len(sel))]
    rows = []
    for attack in attacks:
        fix_seed(2022)
        t0 = time.time()
        for i in range(0, len(sel), args.batch):
            idx = sel[i:i + args.batch]
            x, y, snr = (t[idx].to(DEVICE) for t in (x_all, y_all, snr_all))
            x_adv = craft(attack, model, x, y, snr)
            for row, d in (('none', 'no_defense'), ('akv2', 'adaptive_k_v2_snr')):
                pred = dc._apply_defense(d, x_adv, model, None, CFG, logger)
                rows.append(pd.DataFrame({'attack': attack, 'defense': row, 'snr': snr.cpu(),
                                          'label': y.cpu(), 'correct': pred == y.cpu().numpy()}))
        df = pd.concat(rows)
        acc = df[df.attack == attack].groupby('defense').correct.mean() * 100
        logger.info(f'{name} {attack}: none {acc["none"]:.2f}  akv2 {acc["akv2"]:.2f} '
                    f'({time.time() - t0:.0f}s, n={len(sel)})')
        out = df.groupby(['attack', 'defense', 'snr', 'label']).correct.agg(['sum', 'count'])
        out.to_csv(os.path.join(out_dir, f'{name}{args.tag}.csv'))


if __name__ == '__main__':
    main()
