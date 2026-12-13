"""
IXI atlas-to-patient inference. Based on the official infer_TransMorph.py

What stays exactly as in the official script:
  - model: CONFIGS_TM['TransMorph'], checkpoint = last file in natsorted order
  - data: IXIBrainInferDataset, x = atlas (moving), y = subject (fixed)
  - label warping: one-hot (46 classes) -> bilinear warp -> argmax
  - per-label Dice (dice_val_substruct) + non-positive Jacobian fraction
    (jacobian_determinant_vxm) written to a CSV in the official format,
    so the official analysis.py grouping can be applied.

Memory-only changes:
  - label warping, dice_val and dice_val_substruct are computed one label at a
    time instead of building 46-channel int64 one-hot tensors (2.5 GB each)
  - --resume continues after an interruption, keeping the finished cases.
"""
import argparse, glob, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'TransMorph_repo', 'TransMorph_IXI')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from natsort import natsorted

import utils                                    
from data import datasets, trans               
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph
# EXTRA: Jacobian for cross-dataset table
from jacobian import jacobian_determinant, pct_nonpos     


# EXTRA (memory only): low-memory versions of three official steps
def warp_labels_lowmem(reg_model, x_seg, flow, num_classes=46):
    # = argmax over the 46 bilinearly warped one-hot channels, but one channel at a time
    best_val, def_out = None, None
    for i in range(num_classes):
        w = reg_model([(x_seg == i).float(), flow.float()])
        if best_val is None:
            best_val, def_out = w, torch.zeros_like(x_seg, dtype=torch.long)
        else:
            upd = w > best_val            # keeps the first maximum, like torch.argmax
            best_val = torch.where(upd, w, best_val)
            def_out[upd] = i
    return def_out

def _label_counts(y_pred, y_true, num_clus):
    inter = torch.stack([((y_pred == c) & (y_true == c)).sum() for c in range(num_clus)])
    psum = torch.stack([(y_pred == c).sum() for c in range(num_clus)])
    tsum = torch.stack([(y_true == c).sum() for c in range(num_clus)])
    return inter, psum, tsum

def dice_val_lowmem(y_pred, y_true, num_clus):
    # = utils.dice_val
    inter, psum, tsum = (t.view(1, num_clus) for t in _label_counts(y_pred, y_true, num_clus))
    dsc = (2. * inter) / ((psum + tsum) + 1e-5)
    return torch.mean(torch.mean(dsc, dim=1))

def dice_val_substruct_lowmem(y_pred, y_true, std_idx):
    # = utils.dice_val_substruct (same CSV line)
    inter, psum, tsum = (t.cpu().numpy().astype(np.int64) for t in _label_counts(y_pred, y_true, 46))
    line = 'p_{}'.format(std_idx)
    for i in range(46):
        dsc = (2. * inter[i]) / ((psum[i] + tsum[i]) + 1e-5)
        line = line + ',' + str(dsc)
    return line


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
    ap.add_argument('--resume', action='store_true', help='EXTRA: keep finished cases and continue after an interruption')
    args = ap.parse_args()

    # EXTRA: resolve paths before chdir (official utils.process_label() opens 'label_info.txt' relative to cwd)
    data_dir, weights_dir, out_dir = (os.path.abspath(p) for p in (args.data_dir, args.weights_dir, args.out_dir))
    for sub in ('flows', 'images'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    os.chdir(CODE)

    atlas_dir = os.path.join(data_dir, 'atlas.pkl')
    if not os.path.isfile(atlas_dir):                     
        atlas_dir = os.path.join(data_dir, 'altas.pkl')
    test_dir = os.path.join(data_dir, args.split) + '/'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # EXTRA: CPU fallback
    print('device:', device)

    csv_name = os.path.join(out_dir, 'TransMorph_ncc_1_diffusion_1' + ('_Val' if args.split == 'Val' else ''))
    extra_csv = os.path.join(out_dir, 'per_case_extra.csv')
    extra_header = 'case,file,dice_46_official_print,affine_dice_46,pct_nonpos_vxm,pct_nonpos_l2r,seconds'

    # EXTRA: --resume from the last complete line in per_case_extra.csv
    done = set()
    if args.resume and os.path.isfile(extra_csv) and os.path.isfile(csv_name + '.csv'):
        with open(extra_csv) as f:
            good = [l.rstrip('\n') for l in f.readlines()[1:] if l.count(',') == 6 and l.endswith('\n')]
        done = {int(l.split(',')[0]) for l in good}
        with open(extra_csv, 'w') as f:
            f.write('\n'.join([extra_header] + good) + '\n')
        with open(csv_name + '.csv') as f:
            lines = [l.rstrip('\n') for l in f.readlines()]
        kept = lines[:2] + [l for l in lines[2:] if l.startswith('p_') and l.count(',') == 47
                            and int(l.split(',')[0][2:]) in done]
        with open(csv_name + '.csv', 'w') as f:
            f.write('\n'.join(kept) + '\n')
        print(f'resume: {len(done)} finished cases kept')
    else:
        if os.path.exists(csv_name + '.csv'):
            os.remove(csv_name + '.csv')
        label_names = utils.process_label()  # (dict in the original code)
        csv_writter('TransMorph_ncc_1_diffusion_1', csv_name)
        csv_writter(''.join(',' + label_names[i] for i in range(46)) + ',' + 'non_jec', csv_name)

        # EXTRA: second CSV with per-case summary and the Learn2Reg-style Jacobian
        with open(extra_csv, 'w') as f:
            f.write(extra_header + '\n')


    config = CONFIGS_TM['TransMorph']
    model = TransMorph.TransMorph(config)
    ckpt_name = natsorted(os.listdir(weights_dir))[-1]
    print('Best model: {}'.format(ckpt_name))
    # PyTorch fix
    best_model = torch.load(os.path.join(weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)
    reg_model = utils.register_model(config.img_size, 'bilinear').to(device)
    test_composed = transforms.Compose([trans.Seg_norm(), trans.NumpyType((np.float32, np.int16))])
    files = natsorted(glob.glob(test_dir + '*.pkl'))        # EXTRA: sorted, so case index <-> file is stable
    if args.limit:
        files = files[:args.limit]
    todo = [i for i in range(len(files)) if i not in done]    # EXTRA: global case indices still to run
    print(f'{len(files)} cases in {test_dir}, {len(todo)} to run')
    test_set = datasets.IXIBrainInferDataset([files[i] for i in todo], atlas_dir, transforms=test_composed)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True, drop_last=True)
    eval_dsc_def = utils.AverageMeter()
    eval_dsc_raw = utils.AverageMeter()
    eval_det = utils.AverageMeter()
    with torch.no_grad():
        model.eval()
        for k, data in enumerate(test_loader):
            stdy_idx = todo[k]                                   # EXTRA: index in the full sorted file list
            t0 = time.time()
            x, y, x_seg, y_seg = [t.to(device) for t in data]
            x_in = torch.cat((x, y), dim=1)
            x_def, flow = model(x_in)

            # official: one-hot (46) -> bilinear warp of each channel -> argmax
            # x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=46)      
            # x_seg_oh = x_seg_oh.permute(0, 4, 1, 2, 3).contiguous()             
            # x_segs = [reg_model([x_seg_oh[:, i:i+1].float(), flow]) for i in range(46)]
            # x_segs = torch.cat(x_segs, dim=1)                   # all 46 warped channels at once
            #def_out = torch.argmax(x_segs, dim=1, keepdim=True)

            # EXTRA: same result, low memory
            def_out = warp_labels_lowmem(reg_model, x_seg, flow)
            flow_np = flow.detach().cpu().numpy()[0]
            tar = y.detach().cpu().numpy()[0, 0]
            jac_det = utils.jacobian_determinant_vxm(flow_np)
            line = dice_val_substruct_lowmem(def_out.long(), y_seg.long(), stdy_idx)
            line = line + ',' + str(np.sum(jac_det <= 0) / np.prod(tar.shape))
            csv_writter(line, csv_name)
            eval_det.update(np.sum(jac_det <= 0) / np.prod(tar.shape), x.size(0))
            dsc_trans = dice_val_lowmem(def_out.long(), y_seg.long(), 46).item()
            dsc_raw = dice_val_lowmem(x_seg.long(), y_seg.long(), 46).item()
            eval_dsc_def.update(dsc_trans, x.size(0))
            eval_dsc_raw.update(dsc_raw, x.size(0))

            # EXTRA: save required outputs (flows for all cases, images for the first N)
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
                        f'{pct_nonpos(jacobian_determinant(flow_np)):.6f},{time.time() - t0:.1f}\n')
            print(f'[{stdy_idx + 1}/{len(files)}] {name}  dice(46)={dsc_trans:.4f}  affine={dsc_raw:.4f}  '
                  f'%|J|<=0={100 * np.sum(jac_det <= 0) / np.prod(tar.shape):.3f} ')

    print('Deformed DSC: {:.3f} +- {:.3f}, Affine DSC: {:.3f} +- {:.3f}'.format(
        eval_dsc_def.avg, eval_dsc_def.std, eval_dsc_raw.avg, eval_dsc_raw.std))
    print('deformed det: {}, std: {}'.format(eval_det.avg, eval_det.std))


if __name__ == '__main__':
    main()