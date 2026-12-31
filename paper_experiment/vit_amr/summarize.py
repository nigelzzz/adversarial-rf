"""ViT vs AWN accuracy tables from results/*.csv -> results/comparison.md.

Usage: python summarize.py [results_dir]
"""

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TITLES = {'_main': 'SNR 0..18 dB, 200 bursts per (SNR, modulation)',
          '_sub': 'SNR 0..18 dB, 50 bursts per (SNR, modulation): expensive attacks',
          '_allsnr': 'SNR -20..18 dB, 100 bursts per (SNR, modulation)'}
MODELS = {'awn': 'AWN', 'vit_st': 'ViT', 'awn_at_noise': 'AWN + AT noise (no rot)',
          'awn_at_noise_rot': 'AWN + AT noise (rot)',
          'vit_at_noise': 'ViT + AT noise', 'awn_at_fixed': 'AWN + AT fixed',
          'vit_at_fixed': 'ViT + AT fixed'}
DEFENSES = {'none': 'no input defense', 'akv2': 'with Adaptive-K v2 (non-adaptive attack)'}


def main():
    res = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    lines = ['# ViT vs AWN, white-box accuracy (%)', '',
             'Attacks are crafted on each evaluated model itself.', '']
    for tag, title in TITLES.items():
        found = {m: os.path.join(res, f'{m}{tag}.csv') for m in MODELS}
        missing = [m for m, p in found.items() if not os.path.exists(p)]
        frames = [pd.read_csv(p).assign(model=m) for m, p in found.items() if m not in missing]
        if missing:
            lines += [f'**Missing in "{title}": {", ".join(missing)}**', '']
        if not frames:
            continue
        df = pd.concat(frames)
        g = df.groupby(['defense', 'attack', 'model'])[['sum', 'count']].sum()
        n = int(g['count'].min())
        lines += [f'## {title}', '', f'n = {n}, 95% half-width at most {98 / n ** 0.5:.1f} pp', '']
        for d, d_title in DEFENSES.items():
            sub = g.loc[d]
            t = (100 * sub['sum'] / sub['count']).unstack('model')
            t = t.reindex(index=list(dict.fromkeys(df.attack)),
                          columns=[m for m in MODELS if m not in missing])
            t.columns = [MODELS[m] for m in t.columns]
            lines += [f'### {d_title}', '', '| attack | ' + ' | '.join(t.columns) + ' |',
                      '|---' + '|---:' * len(t.columns) + '|']
            for a, row in t.iterrows():
                cells = ['n/a' if pd.isna(v) else f'{v:.1f}' for v in row]
                lines.append(f'| {a} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    text = '\n'.join(lines)
    with open(os.path.join(res, 'comparison.md'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
