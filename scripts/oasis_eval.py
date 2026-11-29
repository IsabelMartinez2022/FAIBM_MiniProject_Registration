"""
Replaces README Step 4 (uploading to the Learn2Reg leaderboard): scores the
disp_*.npz files from oasis_infer.py offline, using the same steps as
score_case_task_03 in the TransMorph_repo/TransMorph_OASIS/evaluation.py:
  1. upsample the half-resolution float16 field x2 (order 2)
  2. warp the MOVING label map with nearest neighbour (map_coordinates, order 0)
  3. Dice and HD95 for labels 1..35 (labels missing from either map are skipped), averaged
  4. SDlogJ = std(log(clip(jacdet + 3)))   <- '+3' is in the official code, kept as-is

EXTRA: for the cross-dataset table, % |J| <= 0 with the IXI function (jacdet_vxm) and with the Learn2Reg function.

Usage (from the project root):
  python scripts/oasis_eval.py --pkl_dir data/OASIS/Test --disp_dir outputs/oasis/task_03 --out_dir outputs/oasis
"""
import argparse, glob, os, pickle, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'TransMorph_OASIS'))   # for surface_distance
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np
import pandas as pd
from natsort import natsorted
from scipy.ndimage import map_coordinates, zoom
from surface_distance import compute_dice_coefficient, compute_robust_hausdorff, compute_surface_distances
from jacobian import jacobian_determinant, jacdet_vxm, pct_nonpos

N_LABELS = 35


def pkload(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)


def score_case(fixed, moving, disp_half):
    disp_field = np.array([zoom(disp_half[i].astype('float32'), 2, order=2) for i in range(3)])
    jac_det = jacobian_determinant(disp_field)
    log_jac_det = np.log((jac_det + 3).clip(0.000000001, 1000000000))

    D, H, W = fixed.shape
    identity = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing='ij')
    moving_warped = map_coordinates(moving, identity + disp_field, order=0)

    # dice and hd95
    dice, hd95 = {}, {}
    for i in range(1, N_LABELS + 1):
        if ((fixed == i).sum() == 0) or ((moving == i).sum() == 0):
            continue
        dice[i] = compute_dice_coefficient((fixed == i), (moving_warped == i))
        hd95[i] = compute_robust_hausdorff(compute_surface_distances((fixed == i), (moving_warped == i), np.ones(3)), 95.)
    metrics = {
        'Dice': np.mean(list(dice.values())),
        'HD95': np.mean(list(hd95.values())),
        'SDlogJ': log_jac_det.std(),
        'pct_nonpos_vxm': pct_nonpos(jacdet_vxm(disp_field)),
        'pct_nonpos_l2r': pct_nonpos(jac_det),
        'n_labels_scored': len(dice),
    }
    return metrics, dice, hd95, moving_warped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl_dir', required=True)
    ap.add_argument('--disp_dir', required=True)
    ap.add_argument('--out_dir', default='outputs/oasis')
    ap.add_argument('--save_images', type=int, default=10, help='save warped label maps for the first N pairs')
    args = ap.parse_args()
    img_dir = os.path.join(args.out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    # EXTRA: replaces the official file loading
    rows, dice_rows, hd_rows = [], [], []
    # loops over the 19 valiation pairs
    for n, pkl in enumerate(natsorted(glob.glob(os.path.join(args.pkl_dir, '*.pkl')))):
        # same naming rule as in submit_TransMorph.py (p_0438_0439.pkl → 0438_0439 so it's matched to its disp_0438_0439.npz)
        case = os.path.basename(pkl).split('.')[0][2:]             
        npz = os.path.join(args.disp_dir, f'disp_{case}.npz')
        if not os.path.isfile(npz):
            print(f'missing {npz}, skipping')
            continue
        # following the official script in submit_TransMorph.py: x = moving, y = fixed
        x, y, x_seg, y_seg = pkload(pkl)                            
        metrics, dice, hd95, warped = score_case(np.asarray(y_seg), np.asarray(x_seg), np.load(npz)['arr_0'])
        # EXTRA: Collects per-case as well as per-label results
        rows.append({'case': case, **metrics})
        dice_rows.append({'case': case, **{f'label_{k}': v for k, v in dice.items()}})
        hd_rows.append({'case': case, **{f'label_{k}': v for k, v in hd95.items()}})
        
        # EXTRA: saves label maps for a later qualitative evaluation
        if n < args.save_images:
            np.savez_compressed(os.path.join(img_dir, f'{case}_labels.npz'), moving_seg=np.asarray(x_seg, np.int16),
                                fixed_seg=np.asarray(y_seg, np.int16), warped_seg=warped.astype(np.int16))
        print(case, {k: round(float(v), 4) for k, v in metrics.items()})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, 'per_case.csv'), index=False)
    pd.DataFrame(dice_rows).to_csv(os.path.join(args.out_dir, 'per_structure_dice_by_case.csv'), index=False)
    pd.DataFrame(hd_rows).to_csv(os.path.join(args.out_dir, 'per_structure_hd95_by_case.csv'), index=False)
    d = pd.DataFrame(dice_rows).drop(columns='case')
    pd.DataFrame({'label': d.columns, 'dice_mean': d.mean().values, 'dice_std': d.std(ddof=0).values}) \
        .to_csv(os.path.join(args.out_dir, 'per_structure_dice.csv'), index=False)
    summary = df.drop(columns=['case', 'n_labels_scored']).agg(['mean', 'std']).T
    summary['n_cases'] = len(df)
    summary.to_csv(os.path.join(args.out_dir, 'summary.csv'))
    print(f'\nn = {len(df)} pairs\n', summary)
    print('\nReference (README validation row, standard TransMorph): Dice 0.8575 +- 0.0145, SDlogJ 0.1253, HD95 1.4594')


if __name__ == '__main__':
    main()
