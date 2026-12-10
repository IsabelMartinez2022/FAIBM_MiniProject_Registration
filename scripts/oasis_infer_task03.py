"""
Cross-dataset inference: OASIS pretrained TransMorph model evaluated on IXI
(atlas-to-patient: x = atlas [moving], y = IXI subject [fixed]).
- Model weights are kept frozen (eval() + torch.no_grad()), no retraining/fine-tuning.
- Labels are mapped via label_mapping.convert_segmentation(..., "IXI") to the
  common space (valid IDs + ignore_id=255), excluding ignore_id from Dice evaluation.
"""
import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'TransMorph_repo', 'TransMorph_OASIS_task03')
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np
import torch
from natsort import natsorted

import utils
from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph
from jacobian import jacobian_determinant, pct_nonpos
from label_mapping import convert_segmentation, load_label_mapping


def warp_labels_lowmem(reg_model, x_seg, flow, valid_ids, ignore_id=255):
    """Warps valid common labels one channel at a time; non-matched/ignored voxels get ignore_id."""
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
    """Computes per-label Dice and mean Dice over valid common IDs (excluding ignore_id)."""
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
    ap.add_argument('--data_dir', required=True, help='IXI folder containing atlas.pkl and Test/ or Val/')
    ap.add_argument('--split', default='Test', help='IXI split subfolder: Test or Val (default: Test)')
    ap.add_argument('--weights_dir', required=True, help='folder with the OASIS TransMorph checkpoint')
    ap.add_argument('--out_dir', default='outputs/oasis_to_ixi')
    ap.add_argument('--save_images', type=int, default=10, help='save warped image/labels for the first N cases')
    ap.add_argument('--limit', type=int, default=0, help='only run the first N cases (0 = all)')
    args = ap.parse_args()

    mapping_config = load_label_mapping()
    ignore_id = int(mapping_config.get('ignore_id', 255))
    ixi_map = mapping_config['datasets']['IXI']['to_common']
    valid_ids = sorted({int(v) for v in ixi_map.values() if int(v) not in (0, ignore_id)})
    id_to_name = dict(zip(mapping_config['common_label_ids'], mapping_config['common_label_names']))

    data_dir, weights_dir, out_dir = (os.path.abspath(p) for p in (args.data_dir, args.weights_dir, args.out_dir))
    flow_dir = os.path.join(out_dir, 'flows')
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(flow_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.chdir(CODE)

    atlas_path = os.path.join(data_dir, 'atlas.pkl')
    if not os.path.isfile(atlas_path):
        atlas_path = os.path.join(data_dir, 'altas.pkl')
    if not os.path.isfile(atlas_path):
        raise FileNotFoundError(f'Atlas not found in {data_dir}')

    subj_dir = os.path.join(data_dir, args.split) if args.split else data_dir
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    print(f'Valid common labels ({len(valid_ids)}): {valid_ids} | ignore_id={ignore_id}')

    csv_name = os.path.join(out_dir, 'TransMorph_OASIS_on_IXI' + (f'_{args.split}' if args.split else ''))
    extra_csv = os.path.join(out_dir, 'per_case_extra.csv')
    if os.path.exists(csv_name + '.csv'):
        os.remove(csv_name + '.csv')
    csv_writter('TransMorph_OASIS_on_IXI', csv_name)
    csv_writter(''.join(f',{id_to_name[c]}' for c in valid_ids) + ',non_jec', csv_name)
    with open(extra_csv, 'w') as f:
        f.write('case,file,dice_valid_mean,initial_dice_valid_mean,pct_nonpos_vxm,pct_nonpos_l2r,seconds\n')

    config = CONFIGS_TM['TransMorph']
    model = TransMorph.TransMorph(config)
    ckpt_name = natsorted(os.listdir(weights_dir))[-1]
    print('Best model: {}'.format(ckpt_name))
    best_model = torch.load(os.path.join(weights_dir, ckpt_name), map_location=device, weights_only=False)['state_dict']
    model.load_state_dict(best_model)
    model.to(device)
    reg_model = utils.register_model(config.img_size, 'bilinear').to(device)

    # Load atlas once as moving image (x, x_seg)
    atlas_x, atlas_seg = utils.pkload(atlas_path)
    atlas_seg_conv = convert_segmentation(atlas_seg, 'IXI', mapping_config)
    xt = torch.from_numpy(np.ascontiguousarray(np.asarray(atlas_x, dtype=np.float32)[None, None, ...])).to(device)
    x_seg_t = torch.from_numpy(np.ascontiguousarray(np.asarray(atlas_seg_conv, dtype=np.int16)[None, None, ...])).to(device)

    if tuple(xt.shape[2:]) != tuple(config.img_size):
        raise ValueError(f'Atlas shape {tuple(xt.shape[2:])} != model img_size {tuple(config.img_size)}')

    subj_files = natsorted(glob.glob(os.path.join(subj_dir, '*.pkl')))
    if args.limit:
        subj_files = subj_files[:args.limit]
    print(f'{len(subj_files)} subjects in {subj_dir}')

    eval_dsc_def = utils.AverageMeter()
    eval_dsc_raw = utils.AverageMeter()
    eval_det = utils.AverageMeter()

    with torch.no_grad():
        model.eval()
        for stdy_idx, path in enumerate(subj_files):
            t0 = time.time()
            subj_y, subj_seg = utils.pkload(path)
            subj_seg_conv = convert_segmentation(subj_seg, 'IXI', mapping_config)

            yt = torch.from_numpy(np.ascontiguousarray(np.asarray(subj_y, dtype=np.float32)[None, None, ...])).to(device)
            y_seg_t = torch.from_numpy(np.ascontiguousarray(np.asarray(subj_seg_conv, dtype=np.int16)[None, None, ...])).to(device)

            if tuple(yt.shape[2:]) != tuple(config.img_size):
                raise ValueError(f'Subject shape {tuple(yt.shape[2:])} != model img_size {tuple(config.img_size)}')

            x_def, flow = model(torch.cat((xt, yt), dim=1))
            def_out = warp_labels_lowmem(reg_model, x_seg_t, flow, valid_ids=valid_ids, ignore_id=ignore_id)

            flow_np = flow.detach().cpu().numpy()[0]
            tar = yt.detach().cpu().numpy()[0, 0]
            jac_det = utils.jacobian_determinant_vxm(flow_np)
            non_jec_frac = float(np.sum(jac_det <= 0) / np.prod(tar.shape))

            per_label_def, dsc_trans = dice_scores_valid(def_out.long(), y_seg_t.long(), valid_ids)
            _, dsc_raw = dice_scores_valid(x_seg_t.long(), y_seg_t.long(), valid_ids)

            line = f'p_{stdy_idx}' + ''.join(f',{per_label_def[c]}' for c in valid_ids) + f',{non_jec_frac}'
            csv_writter(line, csv_name)

            eval_det.update(non_jec_frac, 1)
            eval_dsc_def.update(dsc_trans, 1)
            eval_dsc_raw.update(dsc_raw, 1)

            case_name = os.path.splitext(os.path.basename(path))[0]
            np.savez_compressed(os.path.join(flow_dir, f'flow_{case_name}.npz'), flow=flow_np.astype(np.float16))
            if stdy_idx < args.save_images:
                np.savez_compressed(
                    os.path.join(img_dir, f'{case_name}.npz'),
                    moving=xt.detach().cpu().numpy()[0, 0].astype(np.float16),
                    fixed=tar.astype(np.float16),
                    warped=x_def.detach().cpu().numpy()[0, 0].astype(np.float16),
                    moving_seg=x_seg_t.detach().cpu().numpy()[0, 0].astype(np.int16),
                    fixed_seg=y_seg_t.detach().cpu().numpy()[0, 0].astype(np.int16),
                    warped_seg=def_out.detach().cpu().numpy()[0, 0].astype(np.int16),
                )

            with open(extra_csv, 'a') as f:
                f.write(
                    f'{stdy_idx},{case_name},{dsc_trans:.6f},{dsc_raw:.6f},{pct_nonpos(jac_det):.6f},'
                    f'{pct_nonpos(jacobian_determinant(flow_np)):.6f},{time.time() - t0:.1f}\n'
                )
            print(
                f'[{stdy_idx + 1}/{len(subj_files)}] {case_name}  dice(valid)={dsc_trans:.4f}  '
                f'init={dsc_raw:.4f}  %|J|<=0={100 * non_jec_frac:.3f}'
            )

    print('Deformed DSC: {:.3f} +- {:.3f}, Initial DSC: {:.3f} +- {:.3f}'.format(
        eval_dsc_def.avg, eval_dsc_def.std, eval_dsc_raw.avg, eval_dsc_raw.std
    ))
    print('non-positive Jacobian fraction: {:.6f} +- {:.6f}'.format(eval_det.avg, eval_det.std))


if __name__ == '__main__':
    main()