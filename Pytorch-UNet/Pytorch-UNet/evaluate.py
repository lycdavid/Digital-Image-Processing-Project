import os
import csv
import argparse
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_loading import CTSplitDataset
from unet import UNet

METRIC_KEYS = ['dice', 'ppv', 'sens', 'iou', 'spec', 'acc', 'f1', 'recall']
DEFAULT_DATA_ROOT = Path('../数据集')


def _compute_binary_maps(mask_pred, mask_true, net):
    if net.n_classes == 1:
        mask_true_fg = mask_true.bool()
        mask_pred_fg = (torch.sigmoid(mask_pred).squeeze(1) > 0.5)
    else:
        assert mask_true.min() >= 0 and mask_true.max() < net.n_classes, 'True mask indices should be in [0, n_classes['
        mask_pred_fg = (mask_pred.argmax(dim=1) == 1)
        mask_true_fg = (mask_true == 1)
    return mask_pred_fg, mask_true_fg


def _compute_sample_metrics(tp, fp, fn, tn, eps=1e-8):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    ppv = (tp + eps) / (tp + fp + eps)
    sens = (tp + eps) / (tp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    spec = (tn + eps) / (tn + fp + eps)
    acc = (tp + tn + eps) / (tp + tn + fp + fn + eps)
    f1 = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    recall = sens
    return {
        'dice': dice,
        'ppv': ppv,
        'sens': sens,
        'iou': iou,
        'spec': spec,
        'acc': acc,
        'f1': f1,
        'recall': recall,
    }


def _init_metric_store():
    return {k: [] for k in METRIC_KEYS}


def _accumulate_metrics(metrics: Dict[str, torch.Tensor], metrics_store, include_in_avg=True, fill_with_one=False):
    if fill_with_one and not include_in_avg:
        for key in METRIC_KEYS:
            metrics_store[key].append(torch.tensor(1.0, device=list(metrics.values())[0].device))
        return
    if not include_in_avg:
        return
    for key, value in metrics.items():
        metrics_store[key].append(value)


def _finalize_metrics(metrics_store):
    def safe_reduce(values, reducer):
        if len(values) == 0:
            return float('nan')
        stacked = torch.stack(values)
        return reducer(stacked).item()

    mean = {k: safe_reduce(v, torch.mean) for k, v in metrics_store.items()}
    std = {k: safe_reduce(v, lambda x: torch.std(x, unbiased=False)) for k, v in metrics_store.items()}
    return mean, std


def _build_loader_from_split(split: str,
                             split_csv_path: Path,
                             data_root: Path,
                             img_scale: float,
                             batch_size: int,
                             num_workers: Optional[int]):
    dataset = CTSplitDataset(data_root, split, split_csv_path, scale=img_scale)
    workers = num_workers if num_workers is not None else os.cpu_count()
    return DataLoader(dataset, shuffle=False, drop_last=False, batch_size=batch_size,
                      num_workers=workers, pin_memory=True)


def _update_visual_candidates(store, sample, target_mid=0.85):
    dice = sample['dice']
    has_fg = sample['has_foreground']
    pred_has_fg = sample['pred_has_foreground']

    if has_fg:
        if store['best_fg'] is None or dice > store['best_fg']['dice']:
            store['best_fg'] = sample
        delta = abs(dice - target_mid)
        if store['mid_fg'] is None or delta < store['mid_fg']['delta']:
            sample_with_delta = dict(sample)
            sample_with_delta['delta'] = delta
            store['mid_fg'] = sample_with_delta
    if (not has_fg) and (not pred_has_fg) and dice >= 0.999:
        if store['bg'] is None:
            store['bg'] = sample


def _to_display_image(img_tensor: torch.Tensor):
    """
    Convert a CHW/HC tensor to an image for visualization without changing the
    original intensity distribution (keep original black background).
    """
    img = img_tensor.detach().cpu().float()
    if img.ndim == 3 and img.shape[0] in (1, 3):
        if img.shape[0] == 1:
            return img[0].numpy()
        return img.permute(1, 2, 0).numpy()
    if img.ndim == 2:
        return img.numpy()
    # Fallback: collapse channels
    return img.reshape(-1, *img.shape[-2:])[0].numpy()


def _build_overlay_image(base_img: np.ndarray, gt_mask: np.ndarray):
    if base_img.ndim == 2:
        overlay = np.stack([base_img, base_img, base_img], axis=-1)
    elif base_img.ndim == 3 and base_img.shape[2] == 1:
        overlay = np.repeat(base_img, 3, axis=2)
    elif base_img.ndim == 3:
        overlay = base_img.copy()
    else:
        overlay = np.stack([base_img.reshape(base_img.shape[-2], base_img.shape[-1])] * 3, axis=-1)
    mask = gt_mask.astype(bool)
    overlay[..., 0][mask] = 1.0
    overlay[..., 1][mask] = 0.0
    overlay[..., 2][mask] = 0.0
    return np.clip(overlay, 0.0, 1.0)


def _prepare_visual_sample_for_grid(sample: Optional[Dict]):
    if sample is None:
        return None
    pred_mask = sample['pred_mask'].float().cpu().numpy()
    true_mask = sample['true_mask'].float().cpu().numpy()
    img_np = _to_display_image(sample['image'])
    overlay = _build_overlay_image(img_np, true_mask)
    return {
        'pred': pred_mask,
        'gt': true_mask,
        'overlay': overlay,
        'dice': sample['dice'],
    }


def _organize_visual_grid_inputs(visuals_by_split: Dict[str, Dict]):
    viz_store = {}
    for split in ['train', 'val', 'test']:
        vis = visuals_by_split.get(split, {})
        viz_store[split] = {
            'high': _prepare_visual_sample_for_grid(vis.get('best_fg')),
            'mid': _prepare_visual_sample_for_grid(vis.get('mid_fg')),
        }
    bg_sample = None
    for split in ['train', 'val', 'test']:
        candidate = _prepare_visual_sample_for_grid(visuals_by_split.get(split, {}).get('bg'))
        if candidate is not None:
            bg_sample = candidate
            break
    return viz_store, bg_sample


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
    fig.suptitle('UNet Prediction (row1) vs. Label (row2) vs. Original+GT (row3)', fontsize=12)

    def _plot_sample(col_idx, sample, title, dice_val=None):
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
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def _evaluate_single_loader(net, dataloader, device, amp, track_visuals=False, include_empty_in_filtered=False):
    net.eval()
    metrics_filled = _init_metric_store()
    metrics_filtered = _init_metric_store()
    visuals = {'best_fg': None, 'mid_fg': None, 'bg': None}

    with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
        for batch in tqdm(dataloader, total=len(dataloader), desc='Validation round', unit='batch', leave=False):
            image, mask_true = batch['image'], batch['mask']
            image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            mask_true = mask_true.to(device=device, dtype=torch.long)

            mask_pred = net(image)
            mask_pred_fg, mask_true_fg = _compute_binary_maps(mask_pred, mask_true, net)

            pred_flat = mask_pred_fg.view(mask_pred_fg.shape[0], -1)
            true_flat = mask_true_fg.view(mask_true_fg.shape[0], -1)
            tp = (pred_flat & true_flat).sum(dim=1).float()
            fp = (pred_flat & ~true_flat).sum(dim=1).float()
            fn = (~pred_flat & true_flat).sum(dim=1).float()
            tn = (~pred_flat & ~true_flat).sum(dim=1).float()

            for i in range(tp.shape[0]):
                sample_metrics = _compute_sample_metrics(tp[i], fp[i], fn[i], tn[i])
                empty_pair = (true_flat[i].sum() == 0) and (pred_flat[i].sum() == 0)
                # filled: 全黑样本计 1；filtered: 根据 include_empty_in_filtered 决定是否纳入
                _accumulate_metrics(sample_metrics, metrics_filled, include_in_avg=True, fill_with_one=empty_pair)
                _accumulate_metrics(
                    sample_metrics,
                    metrics_filtered,
                    include_in_avg=(True if include_empty_in_filtered else not empty_pair),
                    fill_with_one=(empty_pair if include_empty_in_filtered else False),
                )

                if track_visuals:
                    sample_info = {
                        'image': image[i].detach().cpu(),
                        'pred_mask': mask_pred_fg[i].detach().cpu(),
                        'true_mask': mask_true_fg[i].detach().cpu(),
                        'dice': sample_metrics['dice'].item(),
                        'ppv': sample_metrics['ppv'].item(),
                        'sens': sample_metrics['sens'].item(),
                        'has_foreground': bool(mask_true_fg[i].any().item()),
                        'pred_has_foreground': bool(mask_pred_fg[i].any().item()),
                    }
                    _update_visual_candidates(visuals, sample_info)

    mean_filled, std_filled = _finalize_metrics(metrics_filled)
    mean_filtered, std_filtered = _finalize_metrics(metrics_filtered)
    net.train()
    return {
        'filled': mean_filled,
        'filtered': mean_filtered,
        'std': {'filled': std_filled, 'filtered': std_filtered},
        'visuals': visuals,
    }


@torch.inference_mode()
def evaluate(net,
             dataloader=None,
             device=None,
             amp=False,
             *,
             phase_arg: Optional[str] = None,
             split_csv_path: Path = Path('./splits.csv'),
             data_root: Path = DEFAULT_DATA_ROOT,
             img_scale: float = 1.0,
             batch_size: int = 1,
             num_workers: Optional[int] = None,
             visualize: bool = False,
             output_dir: Optional[Path] = None,
             log_metrics: bool = False,
             include_empty_in_filtered: bool = False):
    """
    Evaluate the model on a dataloader or a named split from splits.csv.
    - phase_arg: 'train' | 'val' | 'test' when building dataloader from splits.csv
    - visualize: when True, will pick representative patches across train/val/test and save a grid figure
    """
    if dataloader is None:
        if phase_arg is None:
            raise ValueError('phase_arg must be provided when dataloader is None')
        dataloader = _build_loader_from_split(
            phase_arg, Path(split_csv_path), Path(data_root), img_scale, batch_size, num_workers
        )
    split_name = phase_arg or getattr(getattr(dataloader, 'dataset', None), 'split', None) or 'custom'

    main_eval = _evaluate_single_loader(net, dataloader, device, amp, track_visuals=visualize,
                                        include_empty_in_filtered=include_empty_in_filtered)
    metrics = {
        'filled': main_eval['filled'],
        'filtered': main_eval['filtered'],
        'std': main_eval['std'],
        'phase': split_name,
    }

    if visualize:
        viz_dir = Path(output_dir) if output_dir is not None else Path('./output')
        visuals_by_split = {split_name: main_eval['visuals']}
        for split in ['train', 'val', 'test']:
            if split in visuals_by_split:
                continue
            loader = _build_loader_from_split(split, Path(split_csv_path), Path(data_root),
                                              img_scale, batch_size, num_workers)
            visuals_by_split[split] = _evaluate_single_loader(
                net, loader, device, amp, track_visuals=True, include_empty_in_filtered=include_empty_in_filtered
            )['visuals']
        viz_store, bg_sample = _organize_visual_grid_inputs(visuals_by_split)
        fig_path = viz_dir / f'{split_name}_visual_grid.png'
        save_visual_grid(viz_store, bg_sample, fig_path)
        metrics['visualization'] = {'path': str(fig_path)}

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / f'{split_name}_metrics.csv'
        with open(metrics_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['metric', 'filtered_mean', 'filtered_std', 'filled_mean', 'filled_std'])
            for key in METRIC_KEYS:
                writer.writerow([
                    key,
                    metrics['filtered'].get(key, float('nan')),
                    metrics['std']['filtered'].get(key, float('nan')),
                    metrics['filled'].get(key, float('nan')),
                    metrics['std']['filled'].get(key, float('nan')),
                ])
        metrics['saved_to'] = str(metrics_path)

    if log_metrics:
        def fmt(key):
            mean_val = metrics['filtered'][key]
            std_val = metrics['std']['filtered'][key]
            return f'{mean_val:.4f} ± {std_val:.4f}'

        print(f'Dataset: {data_root} | Split: {split_name}')
        primary = ' | '.join([
            f'Dice: {fmt("dice")}',
            f'PPV: {fmt("ppv")}',
            f'Sensitivity: {fmt("sens")}',
        ])
        additional = ' | '.join([
            f'IoU: {fmt("iou")}',
            f'Specificity: {fmt("spec")}',
            f'Accuracy: {fmt("acc")}',
            f'F1: {fmt("f1")}',
            f'Recall: {fmt("recall")}',
        ])
        print(f'Primary metrics -> {primary}')
        print(f'Additional metrics -> {additional}')

    return metrics


def _get_args():
    parser = argparse.ArgumentParser(description='Evaluate UNet on a chosen split from splits.csv')
    parser.add_argument('--output-dir', '-o', type=str, default='output/Unet_CT',
                        help='Directory containing checkpoint_best.pth and where metrics/visuals are saved')
    parser.add_argument('--phase', '-p', choices=['train', 'val', 'test'], default='test',
                        help='Which split to evaluate (train/val/test)')
    parser.add_argument('--split-csv', type=str, default=str(Path('./splits.csv')), help='Path to split CSV file')
    parser.add_argument('--data-root', type=str, default=str(DEFAULT_DATA_ROOT), help='Dataset root matching CSV paths')
    parser.add_argument('--img-scale', type=float, default=1.0, help='Image scale factor')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=1, help='Number of dataloader workers')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision for evaluation')
    parser.add_argument('--visualize', default=True, help='Enable visualization grid export')
    parser.add_argument('--channels', type=int, default=1, help='Input channels (default 1 for CT)')
    parser.add_argument('--classes', type=int, default=2, help='Number of classes')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling in UNet')
    parser.add_argument('--include-empty-in-filtered', action='store_true', default=True,
                        help='Include all-empty samples in filtered metrics (set to False to drop them)')
    return parser.parse_args()


if __name__ == '__main__':
    args = _get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = UNet(n_channels=args.channels, n_classes=args.classes, bilinear=args.bilinear)
    resolved_output_dir = Path(args.output_dir)
    checkpoint_path = resolved_output_dir / 'checkpoint_best.pth'
    state_dict = torch.load(checkpoint_path, map_location=device)
    # 兼容训练时保存的 mask_values
    state_dict.pop('mask_values', None)
    model.load_state_dict(state_dict)
    model.to(device=device)
    model = model.to(memory_format=torch.channels_last)

    metrics = evaluate(
        net=model,
        dataloader=None,
        device=device,
        amp=args.amp,
        phase_arg=args.phase,
        split_csv_path=Path(args.split_csv),
        data_root=Path(args.data_root),
        img_scale=args.img_scale,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        visualize=args.visualize,
        output_dir=resolved_output_dir,
        log_metrics=True,
        include_empty_in_filtered=args.include_empty_in_filtered
    )
    print(f'完成评估：数据集={args.data_root} | split={args.phase} -> '
          f'Dice={metrics["filtered"]["dice"]:.4f}, '
          f'PPV={metrics["filtered"]["ppv"]:.4f}, Sensitivity={metrics["filtered"]["sens"]:.4f}')
