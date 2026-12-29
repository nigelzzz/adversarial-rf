"""Shared setup: repo imports, the seed-2022 split, model construction."""

import logging
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the repo loads ./data, ./config and ./checkpoint relative to its root

from data_loader.data_loader import Load_Dataset, Dataset_Split  # noqa: E402
from util.config import Config  # noqa: E402
from util.utils import create_model, fix_seed  # noqa: E402

from model import ViTAMR  # noqa: E402

CKPT_DIR = os.path.join(HERE, 'checkpoints')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_logger(path=None):
    logger = logging.getLogger('vit_amr')
    logger.setLevel(logging.INFO)
    logger.handlers = [logging.StreamHandler()]
    if path:
        logger.handlers.append(logging.FileHandler(path, mode='w'))
    for h in logger.handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(message)s', '%H:%M:%S'))
    return logger


def load_split(logger):
    """Exact split the pretrained AWN was trained on (main.py --seed 2022, 60/20/20).

    Any other seed leaks AWN training data into the test set.
    """
    # Same RNG order as main.py: seed, build AWN (consumes torch RNG only), split (numpy RNG)
    fix_seed(2022)
    signals, labels, snrs_all, snrs, mods = Load_Dataset('2016.10a', logger)
    snrs_all = np.asarray(snrs_all)
    train, test, val, test_idx = Dataset_Split(signals, labels, snrs, mods, logger)
    # Dataset_Split only returns test_idx; replay its RNG calls to recover the other two
    fix_seed(2022)
    n, cells = len(signals), len(mods) * len(snrs)
    n_train = int(n * 0.6)
    edges = np.linspace(0, n, num=cells + 1)
    tr_idx, va_idx = [], []
    for k in range(cells):
        rng = range(int(edges[k]), int(edges[k + 1]))
        tr = np.random.choice(rng, size=int(n_train / cells), replace=False)
        rest = list(set(rng) - set(tr))
        te = np.random.choice(rest, size=int((n - n_train) * 0.2 / (cells * 0.4)), replace=False)
        tr_idx.append(tr)
        va_idx.append(list(set(rest) - set(te)))
    tr_idx, va_idx = np.hstack(tr_idx).astype(int), np.hstack(va_idx).astype(int)
    assert torch.equal(signals[tr_idx], train[0]) and torch.equal(signals[va_idx], val[0])
    assert not set(tr_idx) & set(test_idx) and not set(va_idx) & set(test_idx)
    return {'train': (*train, torch.from_numpy(snrs_all[tr_idx])),
            'val': (*val, torch.from_numpy(snrs_all[va_idx])),
            'test': (*test, torch.from_numpy(snrs_all[test_idx])),
            'snrs_all': snrs_all, 'test_idx': test_idx}


def build_model(arch, model_kw=None):
    if arch == 'vit':
        return ViTAMR(**(model_kw or {})).to(DEVICE)
    cfg = Config('2016.10a', train=False)
    cfg.device = DEVICE
    return create_model(cfg, arch).to(DEVICE)


def load_model(path):
    """Load a train.py checkpoint, or the repo's plain AWN state_dict."""
    ck = torch.load(path, map_location=DEVICE, weights_only=True)
    if 'arch' in ck:
        model = build_model(ck['arch'], ck['model_kw'])
        model.load_state_dict(ck['state_dict'])
    else:
        model = build_model('awn')
        model.load_state_dict(ck)
    return model.eval()
