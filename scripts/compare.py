"""
BONUS TASK: compares TransMorph variants on OASIS (same evaluation protocol, scripts/oasis_eval.py).

Input : one folder per model with the files written by oasis_eval.py / oasis_infer.py
        (per_case.csv, per_structure_dice_by_case.csv, per_structure_hd95_by_case.csv, optional inference_cost.csv)
Output: <out_dir>/comparison.csv           mean +- std per model and metric
        <out_dir>/paired_vs_<ref>.csv      paired per-case differences (model - reference) with Wilcoxon p
        <out_dir>/per_structure_delta.csv  per-label mean Dice / HD95 difference (model - reference)
        <out_dir>/figures/*.png

Usage (from the project root):
  python scripts/compare.py --models TransMorph=results/oasis TransMorph-Large=bonus/results/oasis/transmorph-large --ref TransMorph
"""
import argparse, os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ['Dice', 'HD95', 'SDlogJ', 'pct_nonpos_vxm', 'pct_nonpos_l2r']
BETTER = {'Dice': 'higher', 'HD95': 'lower', 'SDlogJ': 'lower', 'pct_nonpos_vxm': 'lower', 'pct_nonpos_l2r': 'lower'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='name=folder pairs, e.g. TransMorph=results/oasis')
    ap.add_argument('--ref', default=None, help='reference model name (default: first)')
    ap.add_argument('--out_dir', default='bonus/results/oasis')
    args = ap.parse_args()

    dirs = dict(m.split('=', 1) for m in args.models)
    names = list(dirs)
    ref = args.ref or names[0]
    fig_dir = os.path.join(args.out_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    per_case = {n: pd.read_csv(os.path.join(d, 'per_case.csv')).set_index('case') for n, d in dirs.items()}
    cases = sorted(set.intersection(*[set(df.index) for df in per_case.values()]))
    per_case = {n: df.loc[cases] for n, df in per_case.items()}

    # 1) mean +- std
    rows = []
    for n in names:
        df = per_case[n]
        row = {'model': n, 'n_cases': len(df)}
        for m in METRICS:
            row[f'{m}_mean'], row[f'{m}_std'] = df[m].mean(), df[m].std(ddof=1)
        cost = os.path.join(dirs[n], 'inference_cost.csv')
        if os.path.isfile(cost):
            c = pd.read_csv(cost)
            row['n_params_M'] = c['n_params_M'].iloc[0]
            row['model_seconds_mean'] = c['model_seconds'].iloc[1:].mean() if len(c) > 1 else c['model_seconds'].iloc[0]  # skip warm-up
            row['peak_gpu_mem_GB'] = c['peak_gpu_mem_GB'].iloc[0]
            row['device'] = c['device'].iloc[0]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'comparison.csv'), index=False)

    # 2) paired differences against the reference
    for n in names:
        if n == ref:
            continue
        prow = []
        for m in METRICS:
            d = per_case[n][m] - per_case[ref][m]
            try:
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                p = float('nan')
            prow.append({'metric': m, 'better_is': BETTER[m], 'mean_diff': d.mean(), 'std_diff': d.std(ddof=1),
                         'n_cases_better': int((d > 0).sum() if BETTER[m] == 'higher' else (d < 0).sum()),
                         'n_cases': len(d), 'wilcoxon_p': p})
        pd.DataFrame(prow).to_csv(os.path.join(args.out_dir, f'paired_{n}_vs_{ref}.csv'), index=False)

    # 3) per-structure deltas
    for kind in ('dice', 'hd95'):
        tabs = {n: pd.read_csv(os.path.join(d, f'per_structure_{kind}_by_case.csv')).set_index('case').loc[cases]
                for n, d in dirs.items()}
        out = pd.DataFrame({n: t.mean() for n, t in tabs.items()})
        for n in names:
            if n != ref:
                out[f'{n}_minus_{ref}'] = out[n] - out[ref]
        out.index.name = 'label'
        out.to_csv(os.path.join(args.out_dir, f'per_structure_{kind}_delta.csv'))

    # 4) figures: boxplots per metric, paired scatter, per-structure Dice delta
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 4))
    for ax, m in zip(axes, METRICS):
        ax.boxplot([per_case[n][m].values for n in names], labels=names, showmeans=True)
        ax.set_title(m + f' ({BETTER[m]} is better)', fontsize=9)
        ax.tick_params(axis='x', labelrotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'boxplots.png'), dpi=120)
    plt.close(fig)

    for n in names:
        if n == ref:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, m in zip(axes, ['Dice', 'HD95']):
            ax.scatter(per_case[ref][m], per_case[n][m])
            lim = [min(per_case[ref][m].min(), per_case[n][m].min()), max(per_case[ref][m].max(), per_case[n][m].max())]
            ax.plot(lim, lim, 'k--', lw=0.8)
            ax.set_xlabel(f'{ref}'); ax.set_ylabel(n); ax.set_title(f'{m} per case')
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f'scatter_{n}_vs_{ref}.png'), dpi=120)
        plt.close(fig)

        dd = pd.read_csv(os.path.join(args.out_dir, 'per_structure_dice_delta.csv')).set_index('label')[f'{n}_minus_{ref}']
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.bar(range(len(dd)), dd.values, color=np.where(dd.values >= 0, 'tab:green', 'tab:red'))
        ax.set_xticks(range(len(dd))); ax.set_xticklabels([l.replace('label_', '') for l in dd.index], fontsize=7)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel('OASIS label'); ax.set_ylabel(f'Dice: {n} - {ref}')
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f'per_structure_dice_delta_{n}_vs_{ref}.png'), dpi=120)
        plt.close(fig)

    print(pd.DataFrame(rows).T)
    print('written to', args.out_dir)


if __name__ == '__main__':
    main()
