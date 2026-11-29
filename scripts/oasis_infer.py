"""
OASIS (Learn2Reg 2021 Task 3) inference. Based on the official
third_party/TransMorph_OASIS/submit_TransMorph.py = README Steps 1-3.
Every change is marked CHANGED.

What stays exactly as in the official script:
  - input pairs read straight from the .pkl files: x = moving, y = fixed
  - flow is downsampled x0.5 (order 2) and stored as float16 in
    disp_<name>.npz: the Learn2Reg submission format the published
    validation numbers were scored on.

Usage (from the project root):
  python scripts/oasis_infer.py --pkl_dir data/OASIS/Test --weights_dir weights/OASIS/TransMorph_ncc_1_dsc_1_diffusion_1 --out_dir outputs/oasis
"""
import argparse, glob, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'third_party', 'TransMorph_OASIS')
sys.path.insert(0, CODE)

import numpy as np
import torch
from natsort import natsorted
from scipy.ndimage import zoom

import utils                                    # official OASIS utils (pkload)
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl_dir', required=True, help='folder with the validation pair .pkl files (OASIS/Test/)')
    ap.add_argument('--weights_dir', required=True, help='folder with the standard TransMorph OASIS checkpoint')
    ap.add_argument('--out_dir', default='outputs/oasis')
    ap.add_argument('--save_images', type=int, default=10, help='save moving/fixed/warped image for the first N pairs')
    ap.add_argument('--limit', type=int, default=0, help='only run the first N pairs (0 = all)')
    args = ap.parse_args()

    save_dir = os.path.join(args.out_dir, 'task_03')                  # README Step 2 (save_dir)
    img_dir = os.path.join(args.out_dir, 'images')
    os.makedirs(save_dir, exist_ok=True)                              # CHANGED: official script assumes it exists
    os.makedirs(img_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # CHANGED: CPU fallback

    config = CONFIGS_TM['TransMorph']                                 # CHANGED (README Step 3): was 'TransMorph-Large'
    model = TransMorph.TransMorph(config)
    ckpt_name = natsorted(os.listdir(args.weights_dir))[-1]           # same checkpoint rule as official (model_idx = -1)
    print('Best model: {}'.format(ckpt_name))
    best_model = torch.load(os.path.join(args.weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)

    file_names = natsorted(glob.glob(os.path.join(args.pkl_dir, '*.pkl')))   # README Step 2 (test_dir)
    if args.limit:
        file_names = file_names[:args.limit]
    print(f'{len(file_names)} pairs in {args.pkl_dir}, device: {device}')

    with torch.no_grad():
        model.eval()
        for stdy_idx, path in enumerate(file_names):
            t0 = time.time()
            x, y, x_seg, y_seg = utils.pkload(path)
            xt = torch.from_numpy(np.ascontiguousarray(x[None, None, ...])).float().to(device)
            yt = torch.from_numpy(np.ascontiguousarray(y[None, None, ...])).float().to(device)
            # CHANGED: os.path.basename instead of .split('\\') (which only works on Windows paths)
            file_name = os.path.basename(path).split('.')[0][2:]
            x_def, flow = model(torch.cat((xt, yt), dim=1))
            flow = flow.cpu().detach().numpy()[0]
            flow_half = np.array([zoom(flow[i], 0.5, order=2) for i in range(3)]).astype(np.float16)
            np.savez(os.path.join(save_dir, 'disp_{}.npz'.format(file_name)), flow_half)
            if stdy_idx < args.save_images:                          # CHANGED: Task 2 asks for registered image examples
                np.savez_compressed(os.path.join(img_dir, f'{file_name}.npz'),
                                    moving=np.asarray(x, np.float16), fixed=np.asarray(y, np.float16),
                                    warped=x_def.cpu().numpy()[0, 0].astype(np.float16))
            print(f'[{stdy_idx + 1}/{len(file_names)}] {file_name}  flow {flow_half.shape}  {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
