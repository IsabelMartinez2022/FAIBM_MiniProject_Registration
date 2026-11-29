"""
Turns the per-label CSV from ixi_infer.py into the numbers reported for IXI.

The grouping is the one in the official third_party/TransMorph_IXI/analysis.py:
30 FreeSurfer labels -> 17 structures (left/right averaged). The official
'Dice mean +- std' is taken over ALL structure x case entries (17 x 115 values).
The assignment asks for mean +- SD across cases, so we report both.

Usage:
  python scripts/ixi_summarize.py --csv outputs/ixi/TransMorph_ncc_1_diffusion_1.csv
"""
import argparse, csv, os
import numpy as np
import pandas as pd

# Copied from analysis.py
OUTSTRUCT = ['Brain-Stem', 'Thalamus', 'Cerebellum-Cortex', 'Cerebral-White-Matter', 'Cerebellum-White-Matter',
             'Putamen', 'VentralDC', 'Pallidum', 'Caudate', 'Lateral-Ventricle', 'Hippocampus', '3rd-Ventricle',
             '4th-Ventricle', 'Amygdala', 'Cerebral-Cortex', 'CSF', 'choroid-plexus']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    args = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.csv))

    with open(args.csv) as f:
        rows = [r for r in csv.reader(f)]
    names = rows[1]                                         # header: '', label names..., 'non_jec'
    data = [r for r in rows[2:] if len(r) > 1 and r[1] != '']

    groups = {s: [i for i, n in enumerate(names) if s in n] for s in OUTSTRUCT}   # same substring rule as analysis.py
    print('Label grouping (check: 30 labels in 17 structures):')
    for s, idx in groups.items():
        print(f'  {s:26s} <- {[names[i] for i in idx]}')
    print('  total labels used:', sum(len(v) for v in groups.values()))

    dice = np.array([[np.mean([float(r[i]) for i in groups[s]]) for s in OUTSTRUCT] for r in data])  # cases x 17
    jac = np.array([float(r[-1]) for r in data]) * 100                                                # percent
    n = len(data)

    per_case = dice.mean(axis=1)
    summary = pd.DataFrame({
        'metric': ['Dice (official: mean/std over all structure x case values)',
                   'Dice (mean/std across cases)',
                   '% |J|<=0 (official, across cases)'],
        'mean': [dice.mean(), per_case.mean(), jac.mean()],
        'std': [dice.std(), per_case.std(), jac.std()],
        'n_cases': [n] * 3,
    })
    extra = os.path.join(out_dir, 'per_case_extra.csv')
    if os.path.isfile(extra):
        e = pd.read_csv(extra)
        summary.loc[len(summary)] = ['% |J|<=0 (Learn2Reg function, for cross-dataset table)',
                                     e.pct_nonpos_l2r.mean(), e.pct_nonpos_l2r.std(ddof=0), len(e)]
        summary.loc[len(summary)] = ['Affine-only Dice over 46 labels (before registration)',
                                     e.affine_dice_46.mean(), e.affine_dice_46.std(ddof=0), len(e)]

    per_struct = pd.DataFrame({'structure': OUTSTRUCT, 'n_labels': [len(groups[s]) for s in OUTSTRUCT],
                               'dice_mean': dice.mean(0), 'dice_std': dice.std(0)}).sort_values('dice_mean', ascending=False)
    pd.DataFrame(dice, columns=OUTSTRUCT).assign(case=range(n), dice_mean=per_case, pct_nonpos_jac=jac) \
        .to_csv(os.path.join(out_dir, 'per_case_17structures.csv'), index=False)
    summary.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
    per_struct.to_csv(os.path.join(out_dir, 'per_structure_dice.csv'), index=False)

    pd.set_option('display.width', 160)
    print('\n', summary.to_string(index=False))
    print('\nReference (repo README, after bilinear label warping): Dice 0.753 +- 0.123, %|J|<=0 1.579 +- 0.328')
    print('\n', per_struct.to_string(index=False))


if __name__ == '__main__':
    main()
