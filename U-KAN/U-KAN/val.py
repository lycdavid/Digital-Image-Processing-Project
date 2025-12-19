#! /data/cxli/miniconda3/envs/th200/bin/python
import argparse
import os
from glob import glob
import random
import numpy as np

import cv2
import torch
import torch.backends.cudnn as cudnn
import pandas as pd
import yaml
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import archs

from dataset import Dataset
from albumentations import Resize


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _resolve_path(path, base_root):
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(base_root, path))


def load_split_csv_all(csv_path, data_root):
    """Load train/val/test pairs from csv."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Split csv not found: {csv_path}')

    df = pd.read_csv(csv_path)
    required_cols = {'split', 'image_path', 'mask_path'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Split csv missing required columns {required_cols}")

    split_map = {'train': [], 'val': [], 'test': []}
    for _, row in df.iterrows():
        split_name = str(row['split']).lower()
        if split_name not in split_map:
            raise ValueError(f'Unexpected split value "{row["split"]}" in {csv_path}')
        img_full = _resolve_path(str(row['image_path']), data_root)
        mask_full = _resolve_path(str(row['mask_path']), data_root)
        if not os.path.exists(img_full):
            raise FileNotFoundError(f"Image path from split csv not found: {img_full}")
        if not os.path.exists(mask_full):
            raise FileNotFoundError(f"Mask path from split csv not found: {mask_full}")
        split_map[split_name].append((img_full, mask_full))

    return split_map


def split_pairs_fallback(pairs, dataseed):
    """Fallback split: 70/10/20 train/val/test."""
    train_pairs, temp_pairs = train_test_split(pairs, test_size=0.3, random_state=dataseed)
    val_pairs, test_pairs = train_test_split(temp_pairs, test_size=2/3, random_state=dataseed)
    return {'train': train_pairs, 'val': val_pairs, 'test': test_pairs}


def compute_sample_metrics(pred_mask, tgt_mask, eps=1e-5):
    """Binary metrics on single sample."""
    pred_bin = pred_mask > 0.5
    tgt_bin = tgt_mask > 0.5

    tp = np.logical_and(pred_bin, tgt_bin).sum()
    tn = np.logical_and(~pred_bin, ~tgt_bin).sum()
    fp = np.logical_and(pred_bin, ~tgt_bin).sum()
    fn = np.logical_and(~pred_bin, tgt_bin).sum()

    union = tp + fp + fn
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    ppv = (tp + eps) / (tp + fp + eps)
    sensitivity = (tp + eps) / (tp + fn + eps)
    iou = 1.0 if union == 0 else (tp + eps) / (union + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)
    f1 = (2 * ppv * sensitivity) / (ppv + sensitivity + eps)
    recall = sensitivity

    has_fg = tgt_bin.sum() > 0
    has_pred = pred_bin.sum() > 0
    bg_perfect = not has_fg and not has_pred

    return {
        'dice': float(dice),
        'ppv': float(ppv),
        'sensitivity': float(sensitivity),
        'iou': float(iou),
        'specificity': float(specificity),
        'accuracy': float(accuracy),
        'f1': float(f1),
        'recall': float(recall),
        'has_fg': has_fg,
        'bg_perfect': bg_perfect,
    }


def _mean_std(arr):
    if len(arr) == 0:
        return 0.0, 0.0
    arr = np.asarray(arr, dtype=np.float32)
    return float(arr.mean()), float(arr.std(ddof=0))


def build_phase_pairs(dataset_name, config, args, img_ext, mask_ext, mask_prefix):
    data_root = os.path.abspath(config['data_dir'])
    split_map = {'train': [], 'val': [], 'test': []}

    if dataset_name == 'ct':
        split_csv_path = args.split_csv if args.split_csv is not None else os.path.join(args.output_dir, args.name, 'splits.csv')
        split_csv_path = os.path.expanduser(split_csv_path)

        if os.path.exists(split_csv_path):
            try:
                split_map = load_split_csv_all(split_csv_path, data_root)
                print(f"Loaded splits from {split_csv_path}: train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}")
                return split_map
            except Exception as e:
                print(f"Failed to read split csv {split_csv_path}: {e}. Falling back to directory scan.")

        image_root = os.path.join(data_root, 'train')
        mask_root = os.path.join(data_root, 'label')
        img_paths = sorted(glob(os.path.join(image_root, '**', f'*{img_ext}'), recursive=True))
        if len(img_paths) == 0:
            raise RuntimeError(f'No images found under {image_root}')

        pairs = []
        for img_path in img_paths:
            case_id = os.path.basename(os.path.dirname(img_path))
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            mask_path = os.path.join(mask_root, case_id, f"{mask_prefix}{base_name}{mask_ext}")
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f'Mask not found for image {img_path}: expected {mask_path}')
            pairs.append((img_path, mask_path))

        split_map = split_pairs_fallback(pairs, config['dataseed'])
        print(f"Generated random split (fallback): train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}")
        return split_map

    # generic datasets: assume flat images/masks folder
    image_root = os.path.join(data_root, dataset_name, 'images')
    mask_root = os.path.join(data_root, dataset_name, 'masks')
    img_paths = sorted(glob(os.path.join(image_root, '*' + img_ext)))
    if len(img_paths) == 0:
        raise RuntimeError(f'No images found under {image_root}')

    pairs = []
    for img_path in img_paths:
        img_id = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(mask_root, img_id + mask_ext)
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f'Mask not found for image {img_id}: expected {mask_path}')
        pairs.append((img_path, mask_path))

    split_map = split_pairs_fallback(pairs, config['dataseed'])
    print(f"Generated random split: train={len(split_map['train'])}, val={len(split_map['val'])}, test={len(split_map['test'])}")
    return split_map


def _prepare_viz_sample(img_path, pred_mask, gt_mask, dice_score, phase, grayscale, target_size):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if img is None:
        return None
    img_resized = cv2.resize(img, target_size)
    if img_resized.ndim == 2:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
    else:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    pred_vis = cv2.resize(pred_mask.astype(np.uint8) * 255, target_size, interpolation=cv2.INTER_NEAREST)
    gt_vis = cv2.resize(gt_mask.astype(np.uint8) * 255, target_size, interpolation=cv2.INTER_NEAREST)
    overlay = img_resized.copy()
    red_mask = gt_vis.astype(bool)
    overlay[red_mask] = (overlay[red_mask] * 0.3 + np.array([255, 0, 0]) * 0.7).astype(np.uint8)
    return {'image': img_resized, 'pred': pred_vis, 'gt': gt_vis, 'overlay': overlay, 'dice': dice_score, 'phase': phase, 'img_path': img_path}


def evaluate_phase(phase, pairs, model, config, transform, grayscale, batch_size, num_workers):
    dataset = Dataset(
        img_ids=[],
        img_dir=None,
        mask_dir=None,
        img_ext=config.get('img_ext', '.png'),
        mask_ext=config.get('mask_ext', '.png'),
        num_classes=config['num_classes'],
        transform=transform,
        pairs=pairs,
        force_gray=grayscale)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False)

    metric_lists = {k: [] for k in ['dice', 'ppv', 'sensitivity', 'iou', 'specificity', 'accuracy', 'f1', 'recall']}
    per_image_rows = []
    viz_candidates = {'high': None, 'mid': None}
    bg_sample = None

    with torch.no_grad():
        for inputs, targets, meta in tqdm(loader, total=len(loader), desc=f'{phase}'):
            inputs = inputs.cuda()
            targets = targets.cuda()
            outputs = model(inputs)
            probs = torch.sigmoid(outputs).cpu().numpy()
            targets_np = targets.cpu().numpy()

            for idx in range(probs.shape[0]):
                pred_mask = probs[idx][0]
                tgt_mask = targets_np[idx][0]
                metrics = compute_sample_metrics(pred_mask, tgt_mask)

                for k in metric_lists:
                    metric_lists[k].append(metrics[k])

                per_image_rows.append({
                    'phase': phase,
                    'img_id': meta['img_id'][idx],
                    'img_path': meta.get('img_path', [''])[idx],
                    **{k: metrics[k] for k in metric_lists}
                })

                # visualization candidates
                img_path = meta.get('img_path', [''])[idx]
                if img_path and metrics['has_fg']:
                    if viz_candidates['high'] is None or metrics['dice'] > viz_candidates['high']['dice']:
                        sample = _prepare_viz_sample(img_path, pred_mask > 0.5, tgt_mask > 0.5, metrics['dice'], phase, grayscale, (config['input_w'], config['input_h']))
                        if sample:
                            viz_candidates['high'] = sample
                    if 0.8 <= metrics['dice'] <= 0.9:
                        current = viz_candidates['mid']
                        closer = current is None or abs(metrics['dice'] - 0.85) < abs(current['dice'] - 0.85)
                        if closer:
                            sample = _prepare_viz_sample(img_path, pred_mask > 0.5, tgt_mask > 0.5, metrics['dice'], phase, grayscale, (config['input_w'], config['input_h']))
                            if sample:
                                viz_candidates['mid'] = sample
                if img_path and metrics['bg_perfect'] and bg_sample is None:
                    sample = _prepare_viz_sample(img_path, pred_mask > 0.5, tgt_mask > 0.5, metrics['dice'], phase, grayscale, (config['input_w'], config['input_h']))
                    if sample:
                        bg_sample = sample

    aggregated = {}
    for k in metric_lists:
        mean, std = _mean_std(metric_lists[k])
        aggregated[k] = mean
        aggregated[f'{k}_std'] = std

    return aggregated, per_image_rows, viz_candidates, bg_sample


def save_visual_grid(viz_store, bg_sample, out_path):
    slots = [
        ('train', 'high', 'train best'),
        ('train', 'mid', 'train 0.8-0.9'),
        ('val', 'high', 'val best'),
        ('val', 'mid', 'val 0.8-0.9'),
        ('test', 'high', 'test best'),
        ('test', 'mid', 'test 0.8-0.9'),
    ]
    fig, axes = plt.subplots(3, 7, figsize=(21, 9))
    fig.suptitle('U-KAN Prediction (row1) vs. Label (row2) vs. Original+GT (row3)', fontsize=12)

    def _plot_sample(col_idx, sample, title, dice_val=None, is_bg=False):
        if sample is None:
            for r in range(3):
                axes[r, col_idx].axis('off')
            axes[0, col_idx].set_title(title)
            return
        header = f"{title}\nDice={dice_val:.3f}" if dice_val is not None else title
        axes[0, col_idx].imshow(sample['pred'], cmap='gray')
        axes[0, col_idx].set_title(header)
        axes[0, col_idx].axis('off')
        axes[1, col_idx].imshow(sample['gt'], cmap='gray')
        axes[1, col_idx].set_title('Label')
        axes[1, col_idx].axis('off')
        axes[2, col_idx].imshow(sample['overlay'])
        axes[2, col_idx].set_title('Original + GT overlay')
        axes[2, col_idx].axis('off')

    for idx, (phase, tier, label) in enumerate(slots):
        sample = viz_store.get(phase, {}).get(tier)
        _plot_sample(idx, sample, label, sample['dice'] if sample else None)

    _plot_sample(6, bg_sample, 'background', 1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='ct_UKAN_woDS_final', help='model name')
    parser.add_argument('--output_dir', default='outputs', help='ouput dir')
    parser.add_argument('--phase', default='test', choices=['train', 'val', 'test', 'all'], help='which split(s) to evaluate')
    parser.add_argument('--split_csv', default='splits.csv', help='optional split csv path; overrides outputs/<name>/splits.csv when provided')
    parser.add_argument('--data_dir', default='../数据集', help='override data_dir in config.yml; useful when split paths are relative to another root')
    parser.add_argument('--visualize',default=True, help='enable qualitative visualization grid')
            
    args = parser.parse_args()

    return args


def main():
    seed_torch()
    args = parse_args()

    with open(f'{args.output_dir}/{args.name}/config.yml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    if args.data_dir is not None:
        config['data_dir'] = os.path.abspath(os.path.expanduser(args.data_dir))
    config['name'] = args.name

    print('-'*20)
    for key in config.keys():
        print('%s: %s' % (key, str(config[key])))
    print('-'*20)

    cudnn.benchmark = True

    model = archs.__dict__[config['arch']](config['num_classes'], config['input_channels'], config['deep_supervision'], embed_dims=config['input_list'])
    model = model.cuda().eval()

    dataset_name = config.get('data_name', config.get('dataset'))
    if dataset_name is None:
        raise KeyError("Config missing 'data_name' (or legacy 'dataset').")
    img_ext = config.get('img_ext', '.png')
    mask_ext = config.get('mask_ext', '.png')
    mask_prefix = config.get('mask_prefix', '')
    grayscale = config.get('grayscale', False)

    if dataset_name == 'busi':
        mask_ext = '_mask.png'
    elif dataset_name in ['glas', 'cvc']:
        mask_ext = '.png'
    config['img_ext'] = img_ext
    config['mask_ext'] = mask_ext

    # load model weights
    ckpt = torch.load(f'{args.output_dir}/{args.name}/model.pth')
    try:
        model.load_state_dict(ckpt)
    except Exception:
        pretrained_dict = {k: v for k, v in ckpt.items() if k in model.state_dict()}
        current_dict = model.state_dict()
        diff_keys = set(current_dict.keys()) - set(pretrained_dict.keys())
        print("Difference in model keys:")
        for key in diff_keys:
            print(f"Key: {key}")
        model.load_state_dict(ckpt, strict=False)

    transform = Compose([
        Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])

    run_name = args.name
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    pairs_map = build_phase_pairs(dataset_name, config, args, img_ext, mask_ext, mask_prefix)
    phases_requested = ['train', 'val', 'test'] if args.phase == 'all' else [args.phase]
    phases_to_run = ['train', 'val', 'test'] if args.visualize else phases_requested

    results = OrderedDict()
    viz_store = {}
    bg_sample = None

    for phase in phases_to_run:
        phase_pairs = pairs_map.get(phase, [])
        if len(phase_pairs) == 0:
            print(f"Skip {phase}: no samples found.")
            continue

        aggregated, per_image_rows, viz_candidates, bg_candidate = evaluate_phase(
            phase, phase_pairs, model, config, transform, grayscale, config['batch_size'], config['num_workers'])
        results[phase] = aggregated

        if args.visualize:
            viz_store[phase] = viz_candidates
            if bg_sample is None and bg_candidate is not None:
                bg_sample = bg_candidate

    for phase in phases_requested:
        if phase not in results:
            continue
        m = results[phase]
        print(f"{phase} Primary -> Dice: {m['dice']:.4f} ± {m['dice_std']:.4f} | PPV: {m['ppv']:.4f} ± {m['ppv_std']:.4f} | Sensitivity: {m['sensitivity']:.4f} ± {m['sensitivity_std']:.4f}")
        print(f"{phase} Additional -> IoU: {m['iou']:.4f} ± {m['iou_std']:.4f} | Specificity: {m['specificity']:.4f} ± {m['specificity_std']:.4f} | Accuracy: {m['accuracy']:.4f} ± {m['accuracy_std']:.4f} | F1: {m['f1']:.4f} ± {m['f1_std']:.4f} | Recall: {m['recall']:.4f} ± {m['recall_std']:.4f}")

    # Save aggregate metrics (no per-image rows) to the run directory.
    if results:
        metrics_rows = []
        for phase in phases_requested:
            if phase in results:
                row = {'phase': phase}
                row.update(results[phase])
                metrics_rows.append(row)
        metrics_csv = os.path.join(run_dir, 'test_metrics.csv')
        pd.DataFrame(metrics_rows).to_csv(metrics_csv, index=False)
        print(f"Saved aggregate metrics to {metrics_csv}")

    if args.visualize and len(viz_store) > 0:
        viz_out = os.path.join(run_dir, 'eval_viz.png')
        save_visual_grid(viz_store, bg_sample, viz_out)
        print(f"Saved visualization grid to {viz_out}")


if __name__ == '__main__':
    main()
