"""
IXI atlas-to-patient inference. Based on the official
third_party/TransMorph_IXI/infer_TransMorph.py; every change is marked CHANGED.

What stays exactly as in the official script:
  - model: CONFIGS_TM['TransMorph'], checkpoint = last file in natsorted order
  - data: IXIBrainInferDataset, x = atlas (moving), y = subject (fixed)
  - label warping: one-hot (46 classes) -> bilinear warp -> argmax
  - per-label Dice (dice_val_substruct) + non-positive Jacobian fraction
    (jacobian_determinant_vxm) written to a CSV in the official format,
    so the official analysis.py grouping can be applied.

Usage (from the project root):
  python scripts/ixi_infer.py --data_dir data/IXI_data --weights_dir weights/IXI/TransMorph_ncc_1_diffusion_1 --out_dir outputs/ixi
"""
import argparse, glob, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'third_party', 'TransMorph_IXI')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import collections, collections.abc
# CHANGED: official data/trans.py uses collections.Sequence, removed in Python 3.10.
# Alias it here so the official file stays untouched.
collections.Sequence = collections.abc.Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from natsort import natsorted

import utils                                    # official IXI utils
from data import datasets, trans                # official IXI data code
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph
from jacobian import jacdet_l2r, pct_nonpos     # CHANGED: extra Jacobian for cross-dataset table


def csv_writter(line, name):
    with open(name + '.csv', 'a') as file:
        file.write(line)
        file.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='folder containing atlas.pkl and Test/')
    ap.add_argument('--split', default='Test', help='Test (paper) or Val')            # CHANGED: official default is Val
    ap.add_argument('--weights_dir', required=True, help='folder with the IXI TransMorph checkpoint')
    ap.add_argument('--out_dir', default='outputs/ixi')
    ap.add_argument('--save_images', type=int, default=10, help='save warped image/labels for the first N cases')
    ap.add_argument('--limit', type=int, default=0, help='only run the first N cases (0 = all); for quick tests')
    args = ap.parse_args()

    # CHANGED: resolve paths before chdir (official utils.process_label() opens 'label_info.txt' relative to cwd)
    data_dir, weights_dir, out_dir = (os.path.abspath(p) for p in (args.data_dir, args.weights_dir, args.out_dir))
    for sub in ('flows', 'images'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    os.chdir(CODE)

    atlas_dir = os.path.join(data_dir, 'atlas.pkl')
    if not os.path.isfile(atlas_dir):                     # the README spells it 'altas.pkl' in one place
        atlas_dir = os.path.join(data_dir, 'altas.pkl')
    test_dir = os.path.join(data_dir, args.split) + '/'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # CHANGED: CPU fallback
    print('device:', device)

    csv_name = os.path.join(out_dir, 'TransMorph_ncc_1_diffusion_1' + ('_Val' if args.split == 'Val' else ''))
    if os.path.exists(csv_name + '.csv'):
        os.remove(csv_name + '.csv')
    label_names = utils.process_label()
    csv_writter('TransMorph_ncc_1_diffusion_1', csv_name)
    csv_writter(''.join(',' + label_names[i] for i in range(46)) + ',' + 'non_jec', csv_name)
    # CHANGED: second CSV with per-case summary and the Learn2Reg-style Jacobian
    extra_csv = os.path.join(out_dir, 'per_case_extra.csv')
    with open(extra_csv, 'w') as f:
        f.write('case,file,dice_46_official_print,affine_dice_46,pct_nonpos_vxm,pct_nonpos_l2r,seconds\n')

    config = CONFIGS_TM['TransMorph']
    model = TransMorph.TransMorph(config)
    ckpt_name = natsorted(os.listdir(weights_dir))[-1]
    print('Best model: {}'.format(ckpt_name))
    best_model = torch.load(os.path.join(weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)
    reg_model = utils.register_model(config.img_size, 'bilinear').to(device)

    test_composed = transforms.Compose([trans.Seg_norm(), trans.NumpyType((np.float32, np.int16))])
    files = natsorted(glob.glob(test_dir + '*.pkl'))        # CHANGED: sorted, so case index <-> file is stable
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} cases in {test_dir}')
    test_set = datasets.IXIBrainInferDataset(files, atlas_dir, transforms=test_composed)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True, drop_last=True)

    eval_dsc_def, eval_dsc_raw, eval_det = utils.AverageMeter(), utils.AverageMeter(), utils.AverageMeter()
    with torch.no_grad():
        model.eval()
        for stdy_idx, data in enumerate(test_loader):
            t0 = time.time()
            x, y, x_seg, y_seg = [t.to(device) for t in data]
            x_def, flow = model(torch.cat((x, y), dim=1))

            x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=46)
            x_seg_oh = torch.squeeze(x_seg_oh, 1).permute(0, 4, 1, 2, 3).contiguous()
            x_segs = torch.cat([reg_model([x_seg_oh[:, i:i + 1, ...].float(), flow.float()]) for i in range(46)], dim=1)
            def_out = torch.argmax(x_segs, dim=1, keepdim=True)
            del x_segs, x_seg_oh

            flow_np = flow.detach().cpu().numpy()[0]
            tar = y.detach().cpu().numpy()[0, 0]
            jac_det = utils.jacobian_determinant_vxm(flow_np)
            line = utils.dice_val_substruct(def_out.long(), y_seg.long(), stdy_idx)
            line = line + ',' + str(np.sum(jac_det <= 0) / np.prod(tar.shape))
            csv_writter(line, csv_name)
            eval_det.update(np.sum(jac_det <= 0) / np.prod(tar.shape), x.size(0))

            dsc_trans = utils.dice_val(def_out.long(), y_seg.long(), 46).item()
            dsc_raw = utils.dice_val(x_seg.long(), y_seg.long(), 46).item()
            eval_dsc_def.update(dsc_trans, x.size(0))
            eval_dsc_raw.update(dsc_raw, x.size(0))

            # CHANGED: save outputs required by Task 2 (flows for all cases, images for the first N)
            name = os.path.splitext(os.path.basename(files[stdy_idx]))[0]
            np.savez_compressed(os.path.join(out_dir, 'flows', f'flow_{name}.npz'), flow=flow_np.astype(np.float16))
            if stdy_idx < args.save_images:
                np.savez_compressed(os.path.join(out_dir, 'images', f'{name}.npz'),
                                    moving=x.cpu().numpy()[0, 0].astype(np.float16),       # atlas
                                    fixed=tar.astype(np.float16),                          # subject
                                    warped=x_def.cpu().numpy()[0, 0].astype(np.float16),
                                    moving_seg=x_seg.cpu().numpy()[0, 0].astype(np.int16),
                                    fixed_seg=y_seg.cpu().numpy()[0, 0].astype(np.int16),
                                    warped_seg=def_out.cpu().numpy()[0, 0].astype(np.int16))
            with open(extra_csv, 'a') as f:
                f.write(f'{stdy_idx},{name},{dsc_trans:.6f},{dsc_raw:.6f},{pct_nonpos(jac_det):.6f},'
                        f'{pct_nonpos(jacdet_l2r(flow_np)):.6f},{time.time() - t0:.1f}\n')
            print(f'[{stdy_idx + 1}/{len(files)}] {name}  dice(46)={dsc_trans:.4f}  affine={dsc_raw:.4f}  '
                  f'%|J|<=0={100 * np.sum(jac_det <= 0) / np.prod(tar.shape):.3f}')

    print('Deformed DSC: {:.3f} +- {:.3f}, Affine DSC: {:.3f} +- {:.3f}'.format(
        eval_dsc_def.avg, eval_dsc_def.std, eval_dsc_raw.avg, eval_dsc_raw.std))
    print('deformed det: {}, std: {}'.format(eval_det.avg, eval_det.std))
    print('NOTE: these printed numbers are over 46 labels. Run scripts/ixi_summarize.py for the reported metric.')


if __name__ == '__main__':
    main()
