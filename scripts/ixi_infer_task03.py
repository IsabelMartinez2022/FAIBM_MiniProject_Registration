"""
Cross-dataset inference: IXI pretrained TransMorph model evaluated on OASIS pairs.
- Model weights are kept frozen (eval() + torch.no_grad()), no retraining/fine-tuning.
- Labels are mapped via label_mapping.convert_segmentation(..., "OASIS") to the
  common space (valid IDs + ignore_id=255), excluding ignore_id from Dice evaluation.
"""
import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'TransMorph_repo', 'TransMorph_IXI_task03')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from natsort import natsorted

import utils
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph
from jacobian import jacobian_determinant, pct_nonpos
from label_mapping import convert_segmentation, load_label_mapping


class OASISPairInferDataset(Dataset):
    """Loads OASIS pair .pkl files (x, y, x_seg, y_seg) and converts labels to common IDs."""
    def __init__(self, file_paths, mapping_config):
        self.paths = file_paths
        self.mapping_config = mapping_config

    def __getitem__(self, index):
        x, y, x_seg, y_seg = utils.pkload(self.paths[index])

        x_seg_conv = convert_segmentation(x_seg, "OASIS", self.mapping_config)
        y_seg_conv = convert_segmentation(y_seg, "OASIS", self.mapping_config)

        x_t = torch.from_numpy(np.ascontiguousarray(np.asarray(x, dtype=np.float32)[None, ...]))
        y_t = torch.from_numpy(np.ascontiguousarray(np.asarray(y, dtype=np.float32)[None, ...]))
        x_seg_t = torch.from_numpy(np.ascontiguousarray(np.asarray(x_seg_conv, dtype=np.int16)[None, ...]))
        y_seg_t = torch.from_numpy(np.ascontiguousarray(np.asarray(y_seg_conv, dtype=np.int16)[None, ...]))
        return x_t, y_t, x_seg_t, y_seg_t

    def __len__(self):
        return len(self.paths)


def warp_labels_lowmem(reg_model, x_seg, flow, valid_ids, ignore_id=255):
    """Warps only valid common labels one channel at a time; unassigned/ignored voxels get ignore_id."""
    best_val = None
    def_out = torch.full_like(x_seg, fill_value=ignore_id, dtype=torch.long)
    for c in valid_ids:
        w = reg_model([(x_seg == c).float(), flow.float()])
        if best_val is None:
            best_val = w
            def_out[w > 0] = c
        else:
            upd = w > best_val
            best_val = torch.where(upd, w, best_val)
            def_out[upd] = c
    return def_out


def dice_scores_valid(y_pred, y_true, valid_ids):
    """Returns per-label Dice dict and mean Dice over valid common IDs (excluding ignore_id)."""
    per_label = {}
    valid_mask = (y_pred != 255) & (y_true != 255)
    for c in valid_ids:
        pred_c = (y_pred == c) & valid_mask
        true_c = (y_true == c) & valid_mask
        inter = (pred_c & true_c).sum().item()
        psum = pred_c.sum().item()
        tsum = true_c.sum().item()
        per_label[c] = (2.0 * inter) / ((psum + tsum) + 1e-5)
    mean_dsc = float(np.mean(list(per_label.values()))) if per_label else 0.0
    return per_label, mean_dsc


def csv_writter(line, name):
    with open(name + '.csv', 'a') as file:
        file.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='folder containing OASIS pair .pkl files (or Test/Val subfolder)')
    ap.add_argument('--split', default='', help='optional subfolder such as Test or Val; leave empty if .pkl are directly in --data_dir')
    ap.add_argument('--weights_dir', required=True, help='folder with the IXI TransMorph checkpoint')
    ap.add_argument('--out_dir', default='outputs/ixi_to_oasis')
    ap.add_argument('--save_images', type=int, default=10, help='save warped image/labels for the first N cases')
    ap.add_argument('--limit', type=int, default=0, help='only run the first N cases (0 = all)')
    ap.add_argument('--resume', action='store_true', help='keep finished cases and continue after an interruption')
    args = ap.parse_args()

    mapping_config = load_label_mapping()
    id_to_name = dict(zip(mapping_config["common_label_ids"], mapping_config["common_label_names"]))
    ignore_id = int(mapping_config.get('ignore_id', 255))
    oasis_map = mapping_config['datasets']['OASIS']['to_common']
    valid_ids = sorted({int(v) for v in oasis_map.values() if int(v) not in (0, ignore_id)})

    data_dir, weights_dir, out_dir = (os.path.abspath(p) for p in (args.data_dir, args.weights_dir, args.out_dir))
    for sub in ('flows', 'images'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    os.chdir(CODE)

    pair_dir = os.path.join(data_dir, args.split) if args.split else data_dir
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    print(f'Valid common labels ({len(valid_ids)}): {valid_ids} | ignore_id={ignore_id}')

    csv_name = os.path.join(out_dir, 'TransMorph_IXI_on_OASIS' + (f'_{args.split}' if args.split else ''))
    extra_csv = os.path.join(out_dir, 'per_case_extra.csv')
    extra_header = 'case,file,dice_valid_mean,affine_dice_valid_mean,pct_nonpos_vxm,pct_nonpos_l2r,seconds'
    expected_commas = 1 + len(valid_ids)  # p_<idx>, <len(valid_ids) labels>, non_jec -> len(valid_ids) + 1 commas

    done = set()
    if args.resume and os.path.isfile(extra_csv) and os.path.isfile(csv_name + '.csv'):
        with open(extra_csv) as f:
            good = [l.rstrip('\n') for l in f.readlines()[1:] if l.count(',') == 6 and l.endswith('\n')]
        done = {int(l.split(',')[0]) for l in good}
        with open(extra_csv, 'w') as f:
            f.write('\n'.join([extra_header] + good) + '\n')
        with open(csv_name + '.csv') as f:
            lines = [l.rstrip('\n') for l in f.readlines()]
        kept = lines[:2] + [
            l for l in lines[2:]
            if l.startswith('p_') and l.count(',') == expected_commas and int(l.split(',')[0][2:]) in done
        ]
        with open(csv_name + '.csv', 'w') as f:
            f.write('\n'.join(kept) + '\n')
        print(f'resume: {len(done)} finished cases kept')
    else:
        if os.path.exists(csv_name + '.csv'):
            os.remove(csv_name + '.csv')
        csv_writter('TransMorph_IXI_on_OASIS', csv_name)
        csv_writter("".join(f",{id_to_name[c]}" for c in valid_ids) + ",non_jec", csv_name)
        with open(extra_csv, 'w') as f:
            f.write(extra_header + '\n')

    config = CONFIGS_TM['TransMorph']
    model = TransMorph.TransMorph(config)
    ckpt_name = natsorted(os.listdir(weights_dir))[-1]
    print('Best model: {}'.format(ckpt_name))
    best_model = torch.load(os.path.join(weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)

    reg_model = utils.register_model(config.img_size, 'bilinear').to(device)
    files = natsorted(glob.glob(os.path.join(pair_dir, '*.pkl')))
    if args.limit:
        files = files[:args.limit]
    todo = [i for i in range(len(files)) if i not in done]
    print(f'{len(files)} cases in {pair_dir}, {len(todo)} to run')

    test_set = OASISPairInferDataset([files[i] for i in todo], mapping_config)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True, drop_last=False)

    eval_dsc_def = utils.AverageMeter()
    eval_dsc_raw = utils.AverageMeter()
    eval_det = utils.AverageMeter()

    with torch.no_grad():
        model.eval()
        for k, data in enumerate(test_loader):
            stdy_idx = todo[k]
            t0 = time.time()
            x, y, x_seg, y_seg = [t.to(device) for t in data]

            if tuple(x.shape[2:]) != tuple(config.img_size):
                raise ValueError(f'Input shape {tuple(x.shape[2:])} != model img_size {tuple(config.img_size)}')

            x_in = torch.cat((x, y), dim=1)
            x_def, flow = model(x_in)

            def_out = warp_labels_lowmem(reg_model, x_seg, flow, valid_ids=valid_ids, ignore_id=ignore_id)
            flow_np = flow.detach().cpu().numpy()[0]
            tar = y.detach().cpu().numpy()[0, 0]
            jac_det = utils.jacobian_determinant_vxm(flow_np)
            non_jec_frac = float(np.sum(jac_det <= 0) / np.prod(tar.shape))

            per_label_def, dsc_trans = dice_scores_valid(def_out.long(), y_seg.long(), valid_ids)
            _, dsc_raw = dice_scores_valid(x_seg.long(), y_seg.long(), valid_ids)

            line = f'p_{stdy_idx}' + ''.join(f',{per_label_def[c]}' for c in valid_ids) + f',{non_jec_frac}'
            csv_writter(line, csv_name)

            eval_det.update(non_jec_frac, x.size(0))
            eval_dsc_def.update(dsc_trans, x.size(0))
            eval_dsc_raw.update(dsc_raw, x.size(0))

            name = os.path.splitext(os.path.basename(files[stdy_idx]))[0]
            np.savez_compressed(os.path.join(out_dir, 'flows', f'flow_{name}.npz'), flow=flow_np.astype(np.float16))
            if stdy_idx < args.save_images:
                np.savez_compressed(
                    os.path.join(out_dir, 'images', f'{name}.npz'),
                    moving=x.cpu().numpy()[0, 0].astype(np.float16),
                    fixed=tar.astype(np.float16),
                    warped=x_def.cpu().numpy()[0, 0].astype(np.float16),
                    moving_seg=x_seg.cpu().numpy()[0, 0].astype(np.int16),
                    fixed_seg=y_seg.cpu().numpy()[0, 0].astype(np.int16),
                    warped_seg=def_out.cpu().numpy()[0, 0].astype(np.int16),
                )

            with open(extra_csv, 'a') as f:
                f.write(
                    f'{stdy_idx},{name},{dsc_trans:.6f},{dsc_raw:.6f},{pct_nonpos(jac_det):.6f},'
                    f'{pct_nonpos(jacobian_determinant(flow_np)):.6f},{time.time() - t0:.1f}\n'
                )
            print(
                f'[{stdy_idx + 1}/{len(files)}] {name}  dice(valid)={dsc_trans:.4f}  '
                f'raw={dsc_raw:.4f}  %|J|<=0={100 * non_jec_frac:.3f}'
            )

    print('Deformed DSC: {:.3f} +- {:.3f}, Raw DSC: {:.3f} +- {:.3f}'.format(
        eval_dsc_def.avg, eval_dsc_def.std, eval_dsc_raw.avg, eval_dsc_raw.std
    ))
    print('deformed det: {}, std: {}'.format(eval_det.avg, eval_det.std))


if __name__ == '__main__':
    main()