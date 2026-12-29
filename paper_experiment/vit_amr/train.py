"""
Two-step training from Li et al., S&P 2025, on RML2016.10a.

  Step 1, standard training:
    python train.py --mode st --opt adamw --lr 1e-3 --wd 0.05 --warmup 2 --rotate --name vit_st
  Step 2, noise-adaptive adversarial training from the step-1 model:
    python train.py --mode at --opt adamw --lr 1e-3 --wd 0.05 --warmup 1 --epochs 40 \\
      --rotate --init checkpoints/vit_st.pt --name vit_at_noise
  Fixed-budget control: add --budget minmax (eps = 0.03 of the burst range at every SNR).

The defaults are the paper's: 100 epochs, batch 512, SGD lr 0.04 with cosine annealing,
PGD-10 with alpha 0.36, adversarial loss only (Alg. 1). With them this reimplementation
underfits (52.9% validation accuracy), hence AdamW in the commands above.
"""

import argparse
import copy
import csv
import os
import time

import torch
import torch.nn.functional as F

from common import CKPT_DIR, DEVICE, build_model, fix_seed, get_logger, load_model, load_split
from noise_adaptive import minmax_eps, noise_adaptive_eps, pgd


def budget_fn(args):
    if args.budget == 'noise':
        return noise_adaptive_eps
    return lambda x, snr: minmax_eps(x, args.eps)


def accuracy(model, data, attack=None, batch=512):
    model.eval()
    correct = 0
    x_all, y_all, s_all = data
    for i in range(0, len(x_all), batch):
        x, y = x_all[i:i + batch], y_all[i:i + batch]
        if attack:
            x = attack(x, y, s_all[i:i + batch])
        with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.bfloat16):
            correct += (model(x)[0].argmax(1) == y).sum().item()
    return correct / len(x_all)


def rotate(x):
    """Random carrier phase per burst. A label-preserving augmentation, not in the paper."""
    t = torch.rand(len(x), 1, device=x.device) * 2 * torch.pi
    c, s = t.cos(), t.sin()
    return torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['st', 'at'], required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--arch', default='vit', help="'vit' or a model of the repo, e.g. 'awn'")
    p.add_argument('--init', help='Checkpoint to start from (paths relative to this folder)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--opt', choices=['sgd', 'adamw'], default='sgd')
    p.add_argument('--lr', type=float, default=0.04)
    p.add_argument('--wd', type=float, default=5e-4)
    p.add_argument('--warmup', type=int, default=0, help='Linear warm-up epochs')
    p.add_argument('--budget', choices=['noise', 'minmax'], default='noise')
    p.add_argument('--eps', type=float, default=0.03, help='Budget for --budget minmax')
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--alpha', type=float, default=0.36, help='PGD step relative to eps')
    p.add_argument('--clean_weight', type=float, default=0.0,
                   help='Weight of the clean loss in AT (paper: 0)')
    p.add_argument('--corr', choices=['transpose', 'hermitian'], default='transpose')
    p.add_argument('--no_feature', action='store_true', help='Raw IQ only (paper ablation)')
    p.add_argument('--rotate', action='store_true', help='Random phase augmentation')
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=2022)
    p.add_argument('--max_batches', type=int, default=0, help='Per epoch, for smoke tests')
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    here = os.path.dirname(os.path.abspath(__file__))
    args = p.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    out = os.path.join(CKPT_DIR, args.name)
    logger = get_logger(out + '.log')
    logger.info(vars(args))
    split = load_split(logger)
    train = [t.to(DEVICE) for t in split['train']]
    val = [t.to(DEVICE) for t in split['val']]
    # Robust validation accuracy on a stratified 1/8 of the validation set
    val_adv = [t[::8] for t in val]

    torch.set_float32_matmul_precision('high')
    fix_seed(args.seed)
    model_kw = dict(corr=args.corr, use_feature=not args.no_feature, drop=args.drop)
    if args.init:
        path = args.init if os.path.isabs(args.init) else os.path.join(here, args.init)
        ck = torch.load(path, map_location='cpu', weights_only=True)
        model = load_model(path)
        args.arch, model_kw = (ck['arch'], ck['model_kw']) if 'arch' in ck else ('awn', {})
    else:
        model = build_model(args.arch, model_kw)
        if args.arch != 'vit':
            model_kw = {}
    logger.info(f'{args.arch}: {sum(q.numel() for q in model.parameters())} parameters')

    if args.opt == 'sgd':
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(train[0])
    n_batch = n // args.batch
    if args.max_batches:
        n_batch = min(n_batch, args.max_batches)
    total, warm = args.epochs * n_batch, args.warmup * n_batch
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total - warm)
    sched = cos if not warm else torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, warm), cos], [warm])

    get_eps = budget_fn(args)
    # Shares parameters and train/eval mode with `model`; ~30% faster PGD on an RTX 5060 Ti
    net = torch.compile(model) if args.compile else model

    def attack(x, y, snr):
        return pgd(net, x, y, get_eps(x, snr), args.steps, args.alpha, amp=True)

    best = -1.0
    log_file = open(out + '.csv', 'w', newline='', buffering=1)
    log = csv.writer(log_file)
    log.writerow(['epoch', 'loss', 'val_clean', 'val_robust', 'sec'])
    for epoch in range(1, args.epochs + 1):
        t0, loss_sum = time.time(), 0.0
        perm = torch.randperm(n, device=DEVICE)
        for b in range(n_batch):
            x, y, snr = (t[perm[b * args.batch:(b + 1) * args.batch]] for t in train)
            if args.rotate:
                x = rotate(x)
            if args.mode == 'at':
                model.eval()  # craft without dropout / batch-norm updates
                x_in = attack(x, y, snr)
            else:
                x_in = x
            model.train()
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                logits, regu = net(x_in)
                loss = F.cross_entropy(logits.float(), y) + sum(regu)
                if args.mode == 'at' and args.clean_weight > 0:
                    logits, regu = net(x)
                    clean = F.cross_entropy(logits.float(), y) + sum(regu)
                    loss = (1 - args.clean_weight) * loss + args.clean_weight * clean
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.detach()
        clean = accuracy(model, val)
        robust = accuracy(model, val_adv, attack) if args.mode == 'at' else float('nan')
        score = robust if args.mode == 'at' else clean
        row = [epoch, f'{loss_sum.item() / n_batch:.4f}', f'{clean:.4f}', f'{robust:.4f}',
               f'{time.time() - t0:.0f}']
        log.writerow(row)
        logger.info('epoch %s loss %s val_clean %s val_robust %s (%ss)' % tuple(row))
        if score > best:
            best = score
            torch.save({'arch': args.arch, 'model_kw': model_kw, 'epoch': epoch,
                        'args': vars(args), 'state_dict': copy.deepcopy(model.state_dict())},
                       out + '.pt')
    logger.info(f'best score {best:.4f}; saved {out}.pt')


if __name__ == '__main__':
    main()
