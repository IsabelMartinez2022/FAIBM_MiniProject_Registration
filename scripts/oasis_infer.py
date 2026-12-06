"""
OASIS (Learn2Reg 2021 Task 3) inference. Based on the official
TransMorph_repo/TransMorph_OASIS/submit_TransMorph.py = README Steps 1-3.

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
CODE = os.path.join(ROOT, 'TransMorph_repo', 'TransMorph_OASIS')
sys.path.insert(0, CODE)

import numpy as np
import torch
from natsort import natsorted
from scipy.ndimage import zoom

import utils                                    
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl_dir', required=True, help='folder with the validation pair .pkl files (OASIS/Test/)')
    ap.add_argument('--weights_dir', required=True, help='folder with the OASIS checkpoint of the chosen --variant')
    ap.add_argument('--variant', default='TransMorph', choices=['TransMorph', 'TransMorph-Large'],
                    help='EXTRA (bonus task): model configuration; default = standard TransMorph (Task 2)')
    ap.add_argument('--ckpt', default=None, help='EXTRA: checkpoint file name inside --weights_dir (default: last in natural order)')
    ap.add_argument('--out_dir', default='outputs/oasis')
    ap.add_argument('--save_images', type=int, default=3, help='save moving/fixed/warped image for the first N pairs')
    ap.add_argument('--limit', type=int, default=0, help='only run the first N pairs (0 = all)')
    args = ap.parse_args()

    save_dir = os.path.join(args.out_dir, 'task_03')                  # README Step 2 (save_dir)
    img_dir = os.path.join(args.out_dir, 'images')
    # EXTRA
    os.makedirs(save_dir, exist_ok=True)                             
    os.makedirs(img_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # EXTRA: CPU fallback
    # EXTRA (README Step 3): standard 'TransMorph' by default (Task 2); 'TransMorph-Large' for the bonus task
    config = CONFIGS_TM[args.variant]
    model = TransMorph.TransMorph(config)
    n_params = sum(p.numel() for p in model.parameters())
    ckpt_name = args.ckpt or natsorted(os.listdir(args.weights_dir))[-1]   # same checkpoint as official (model_idx = -1)
    print('Variant: {} ({:.1f} M parameters)'.format(args.variant, n_params / 1e6))
    print('Best model: {}'.format(ckpt_name))
    best_model = torch.load(os.path.join(args.weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)

    file_names = natsorted(glob.glob(os.path.join(args.pkl_dir, '*.pkl')))   # README Step 2 (test_dir)
    if args.limit:
        file_names = file_names[:args.limit]
    print(f'{len(file_names)} pairs in {args.pkl_dir}, device: {device}')

    # EXTRA (bonus): per-case inference time and peak GPU memory, for the cost comparison
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    stats = []
    with torch.no_grad():
        model.eval()
        for stdy_idx, path in enumerate(file_names):
            t0 = time.time()
            x, y, x_seg, y_seg = utils.pkload(path)
            xt = torch.from_numpy(np.ascontiguousarray(x[None, None, ...])).float().to(device)
            yt = torch.from_numpy(np.ascontiguousarray(y[None, None, ...])).float().to(device)
            # EXTRA: to avoid incompatibilities with non-Windows devices, os.path.basename instead of .split('\\')
            file_name = os.path.basename(path).split('.')[0][2:]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_model = time.time()
            x_def, flow = model(torch.cat((xt, yt), dim=1))
            if device.type == 'cuda':
                torch.cuda.synchronize()
            stats.append({'case': file_name, 'model_seconds': time.time() - t_model})
            flow = flow.cpu().detach().numpy()[0]
            flow_half = np.array([zoom(flow[i], 0.5, order=2) for i in range(3)]).astype(np.float16)
            np.savez(os.path.join(save_dir, 'disp_{}.npz'.format(file_name)), flow_half)
            
            # EXTRA: saving registered image examples
            if stdy_idx < args.save_images:                         
                np.savez_compressed(os.path.join(img_dir, f'{file_name}.npz'),
                                    moving=np.asarray(x, np.float16), fixed=np.asarray(y, np.float16),
                                    warped=x_def.cpu().numpy()[0, 0].astype(np.float16))
            print(f'[{stdy_idx + 1}/{len(file_names)}] {file_name}  flow {flow_half.shape}  {time.time() - t0:.1f}s')

    # EXTRA (bonus): model cost summary
    import pandas as pd
    df = pd.DataFrame(stats)
    df['variant'] = args.variant
    df['n_params_M'] = n_params / 1e6
    df['peak_gpu_mem_GB'] = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else float('nan')
    df['device'] = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    df.to_csv(os.path.join(args.out_dir, 'inference_cost.csv'), index=False)


if __name__ == '__main__':
    main()
