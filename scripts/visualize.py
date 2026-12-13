"""
Figures of the three saved images (moving, fixed, warped) for IXI or OASIS.

For each case it saves one PNG with the middle slice along each of the three
volume axes (rows) of the moving, fixed and warped image (columns).

Input : <out_dir>/images/<case>.npz, written by the inference scripts (--save_images)
Output: results/figures/<ixi or oasis>/<case>.png (change with --fig_dir)
"""
import argparse, glob, os

import matplotlib
matplotlib.use('Agg')                      # write files only, no window
import matplotlib.pyplot as plt
import numpy as np


def mid(vol, axis):
    return np.take(vol, vol.shape[axis] // 2, axis=axis)


def save_figure(npz_path, case, png_path):
    d = np.load(npz_path)
    imgs = [('Moving', d['moving']), ('Fixed', d['fixed']), ('Warped (moving after registration)', d['warped'])]
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for r in range(3):
        for c, (title, vol) in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(np.rot90(mid(vol.astype(np.float32), r)), cmap='gray')   # rot90: display orientation only
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11)
        axes[r, 0].set_ylabel(f'axis {r}, middle slice', fontsize=10)
    fig.suptitle(case, fontsize=13)
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True, help='the --out_dir used for inference (outputs/ixi or outputs/oasis)')
    ap.add_argument('--case', default=None, help='e.g. subject_1 or 0438_0439; default: all saved cases')
    ap.add_argument('--fig_dir', default=None, help='default: results/figures/<name of out_dir>')
    args = ap.parse_args()

    img_dir = os.path.join(args.out_dir, 'images')
    if args.case:
        cases = [args.case]
    else:   # skip the *_labels.npz files that oasis_eval.py writes into the same folder
        cases = sorted(os.path.splitext(os.path.basename(p))[0]
                       for p in glob.glob(os.path.join(img_dir, '*.npz')) if not p.endswith('_labels.npz'))
    if not cases:
        print(f'No saved images in {img_dir}. Run inference with --save_images first.')
        return

    fig_dir = args.fig_dir or os.path.join('results', 'figures', os.path.basename(os.path.normpath(args.out_dir)))
    os.makedirs(fig_dir, exist_ok=True)
    for case in cases:
        png = os.path.join(fig_dir, f'{case}.png')
        save_figure(os.path.join(img_dir, f'{case}.npz'), case, png)
        print('saved', png)


if __name__ == '__main__':
    main()