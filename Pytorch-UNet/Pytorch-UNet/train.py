import argparse
import logging
import os
import sys
import csv
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import wandb
from evaluate import evaluate
from unet import UNet
from utils.data_loading import BasicDataset, CarvanaDataset, CTDataset, CTSplitDataset, compute_mask_values
from utils.dice_score import dice_loss

data_root = Path('../数据集')
dir_img = data_root / 'train'
dir_mask = data_root / 'label'
output_dir = Path('./output')
default_run_name = 'Unet_CT'
dir_checkpoint = output_dir / default_run_name
default_split_mode = 'csv'  # csv时固定用csv里面切分，或者选用 'random'，重新进行随机划分（默认70/10/20）
default_split_csv = Path('./splits.csv')  # 使用csv模式，使用这里的划分，使用random，划分到这个路径


def save_split_csv(dataset, splits, csv_path):
    """
    Save dataset splits to a CSV with columns: split,image_path,mask_path.
    Currently supports CTDataset (paths under root/train and root/label).
    """
    if not isinstance(dataset, CTDataset):
        logging.warning('Saving split CSV is only supported for CTDataset; skipping export.')
        return

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['split', 'image_path', 'mask_path'])
        for split_name, subset in splits.items():
            for idx in subset.indices:
                img_rel, mask_rel = dataset.image_mask_relative_paths(idx)
                writer.writerow([split_name, img_rel.as_posix(), mask_rel.as_posix()])
    logging.info(f'Wrote split CSV to {csv_path}')


def train_model(
        model,
        device,
        split_mode: str = default_split_mode,
        split_csv_path: str = default_split_csv,
        checkpoint_dir: Path = dir_checkpoint,
        epochs: int =200,
        batch_size: int = 4,
        learning_rate: float = 1e-5,
        val_percent: float = 15/95,
        test_percent: float = 20/95,
        save_checkpoint: bool = True,
        img_scale: float = 1.0,
        amp: bool = False,
        weight_decay: float = 1e-8,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
        num_workers: Optional[int] = None,
):
    # 1. Create dataset
    dataset = None
    mask_values = None
    split_csv_path = Path(split_csv_path)
    if split_mode == 'csv':
        if not split_csv_path.is_file():
            raise RuntimeError(f'Split mode set to "csv" but file not found at {split_csv_path}')

        with open(split_csv_path, newline='') as csv_file:
            reader = csv.DictReader(csv_file)
            mask_paths = [data_root / row['mask_path'] for row in reader if row.get('mask_path')]
        if not mask_paths:
            raise RuntimeError(f'No mask paths found in CSV {split_csv_path}')
        mask_values = compute_mask_values(mask_paths)

        train_set = CTSplitDataset(data_root, 'train', split_csv_path, img_scale, mask_values=mask_values)
        val_set = CTSplitDataset(data_root, 'val', split_csv_path, img_scale, mask_values=mask_values)
        test_set = CTSplitDataset(data_root, 'test', split_csv_path, img_scale, mask_values=mask_values)
        n_train, n_val, n_test = len(train_set), len(val_set), len(test_set)
        if n_train <= 0 or n_val <= 0 or n_test <= 0:
            raise RuntimeError(f'CSV {split_csv_path} must include non-empty train/val/test splits')
    else:
        try:
            dataset = CTDataset(data_root, img_scale)
        except RuntimeError as e:
            logging.warning(f'Falling back to flat dataset loader: {e}')
            try:
                dataset = CarvanaDataset(dir_img, dir_mask, img_scale)
            except (AssertionError, RuntimeError, IndexError):
                dataset = BasicDataset(dir_img, dir_mask, img_scale)

        # 2. Split into train / validation / test partitions
        n_total = len(dataset)
        n_val = int(n_total * val_percent)
        n_test = int(n_total * test_percent)
        n_train = n_total - n_val - n_test
        if n_train <= 0 or n_val <= 0 or n_test <= 0:
            raise RuntimeError('Not enough data to split into train/val/test with the requested ratios')

        train_set, val_set, test_set = random_split(
            dataset,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(0)
        )
        mask_values = getattr(dataset, 'mask_values', None)
        try:
            save_split_csv(dataset, {'train': train_set, 'val': val_set, 'test': test_set}, split_csv_path)
        except Exception as exc:
            logging.warning(f'Failed to save split CSV: {exc}')

    # 3. Create data loaders
    workers = num_workers if num_workers is not None else os.cpu_count()
    loader_args = dict(batch_size=batch_size, num_workers=workers, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **loader_args)

    # (Initialize logging)
    experiment = wandb.init(project='U-Net', resume='allow', anonymous='must')
    experiment.config.update(
        dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
             val_percent=val_percent, test_percent=test_percent,
             save_checkpoint=save_checkpoint, img_scale=img_scale, amp=amp,
             split_mode=split_mode, split_csv=str(split_csv_path),
             num_workers=workers)
    )

    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size:   {n_train}
        Validation size: {n_val}
        Test size:       {n_test}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Images scaling:  {img_scale}
        Split mode:      {split_mode} ({split_csv_path})
        Mixed Precision: {amp}
    ''')

    # 4. Set up the optimizer, the loss, the learning rate scheduler and the loss scaling for AMP
    optimizer = optim.RMSprop(model.parameters(),
                              lr=learning_rate, weight_decay=weight_decay, momentum=momentum, foreach=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)  # goal: maximize Dice score
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = nn.CrossEntropyLoss() if model.n_classes > 1 else nn.BCEWithLogitsLoss()
    global_step = 0
    best_val_dice = -1.0

    def fmt_metric(val):
        return 'nan' if val != val else f'{val:.4f}'

    # 5. Begin training
    checkpoint_dir = Path(checkpoint_dir)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch['image'], batch['mask']

                assert images.shape[1] == model.n_channels, \
                    f'Network has been defined with {model.n_channels} input channels, ' \
                    f'but loaded images have {images.shape[1]} channels. Please check that ' \
                    'the images are loaded correctly.'

                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
                    masks_pred = model(images)
                    if model.n_classes == 1:
                        loss = criterion(masks_pred.squeeze(1), true_masks.float())
                        loss += dice_loss(F.sigmoid(masks_pred.squeeze(1)), true_masks.float(), multiclass=False)
                    else:
                        loss = criterion(masks_pred, true_masks)
                        loss += dice_loss(
                            F.softmax(masks_pred, dim=1).float(),
                            F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float(),
                            multiclass=True
                        )

                optimizer.zero_grad(set_to_none=True)
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                grad_scaler.step(optimizer)
                grad_scaler.update()

                pbar.update(images.shape[0])
                global_step += 1
                epoch_loss += loss.item()
                experiment.log({
                    'train loss': loss.item(),
                    'step': global_step,
                    'epoch': epoch
                })
                pbar.set_postfix(**{'loss (batch)': loss.item()})

        # End of epoch evaluation on validation and test sets
        # Use metrics that set empty-pair cases (all black GT/pred) to 1.0 to avoid 0/0.
        val_metrics = evaluate(model, val_loader, device, amp, include_empty_in_filtered=True)
        test_metrics = evaluate(model, test_loader, device, amp, include_empty_in_filtered=True)

        val_primary = val_metrics['filtered']
        test_primary = test_metrics['filtered']

        val_dice = val_primary['dice']
        scheduler.step(0 if val_dice != val_dice else val_dice)

        logging.info(
            f'Validation (empty pairs = 1) -> Dice: {fmt_metric(val_primary["dice"])}, '
            f'PPV: {fmt_metric(val_primary["ppv"])}, '
            f'Sensitivity: {fmt_metric(val_primary["sens"])}'
        )
        logging.info(
            f'Test (empty pairs = 1) -> Dice: {fmt_metric(test_primary["dice"])}, '
            f'PPV: {fmt_metric(test_primary["ppv"])}, '
            f'Sensitivity: {fmt_metric(test_primary["sens"])}'
        )

        histograms = {}
        for tag, value in model.named_parameters():
            tag = tag.replace('/', '.')
            if not (torch.isinf(value) | torch.isnan(value)).any():
                histograms['Weights/' + tag] = wandb.Histogram(value.data.cpu())
            if value.grad is not None and not (torch.isinf(value.grad) | torch.isnan(value.grad)).any():
                histograms['Gradients/' + tag] = wandb.Histogram(value.grad.data.cpu())

        try:
            experiment.log({
                'learning rate': optimizer.param_groups[0]['lr'],
                'validation Dice (empty=1)': val_primary['dice'],
                'validation PPV (empty=1)': val_primary['ppv'],
                'validation Sensitivity (empty=1)': val_primary['sens'],
                'test Dice (empty=1)': test_primary['dice'],
                'test PPV (empty=1)': test_primary['ppv'],
                'test Sensitivity (empty=1)': test_primary['sens'],
                'step': global_step,
                'epoch': epoch,
                **histograms
            })
        except Exception as exc:
            logging.debug(f'W&B logging failed: {exc}')

        if save_checkpoint and val_dice == val_dice and val_dice > best_val_dice:
            best_val_dice = val_dice
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            state_dict = model.state_dict()
            state_dict['mask_values'] = mask_values if mask_values is not None else []
            torch.save(state_dict, str(checkpoint_dir / 'checkpoint_best.pth'))
            logging.info(f'New best model saved to {checkpoint_dir} with empty-pair=1 val Dice: {val_dice:.4f}')


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=200, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=2, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=1e-5,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=1.0, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=15.789,
                        help='Validation split ratio in percent (default approximates 60/15/20 train/val/test)')
    parser.add_argument('--test', dest='test', type=float, default=21.053,
                        help='Test split ratio in percent (default approximates 60/15/20 train/val/test)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')
    parser.add_argument('--channels', '-i', type=int, default=1,
                        help='Number of input channels. Default=1 for CT images; set to 3 for RGB data.')
    parser.add_argument('--split-mode', choices=['csv', 'random'], default=default_split_mode,
                        help='Use predefined splits from CSV or create a new random split and save it.')
    parser.add_argument('--split-csv', type=str, default=str(default_split_csv),
                        help='Path to split CSV (read when split-mode=csv, overwritten when split-mode=random)')
    parser.add_argument('--output-dir', type=str, default=str(output_dir),
                        help='Base directory to save outputs/checkpoints')
    parser.add_argument('--name', type=str, default=default_run_name,
                        help='Run name; checkpoints/metrics saved under output-dir/name')
    parser.add_argument('--num-workers', type=int, default=24,
                        help='Number of DataLoader workers (default: os.cpu_count())')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # Change here to adapt to your data
    # n_channels=3 for RGB images
    # n_classes is the number of probabilities you want to get per pixel
    model = UNet(n_channels=args.channels, n_classes=args.classes, bilinear=args.bilinear)
    model = model.to(memory_format=torch.channels_last)

    logging.info(f'Network:\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output channels (classes)\n'
                 f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling')

    if args.load:
        state_dict = torch.load(args.load, map_location=device)
        del state_dict['mask_values']
        model.load_state_dict(state_dict)
        logging.info(f'Model loaded from {args.load}')

    model.to(device=device)
    checkpoint_dir = Path(args.output_dir) / args.name
    try:
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            test_percent=args.test / 100,
            amp=args.amp,
            split_mode=args.split_mode,
            split_csv_path=args.split_csv,
            checkpoint_dir=checkpoint_dir,
            num_workers=args.num_workers
        )
    except torch.cuda.OutOfMemoryError:
        logging.error('Detected OutOfMemoryError! '
                      'Enabling checkpointing to reduce memory usage, but this slows down training. '
                      'Consider enabling AMP (--amp) for fast and memory efficient training')
        torch.cuda.empty_cache()
        model.use_checkpointing()
        train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            test_percent=args.test / 100,
            amp=args.amp,
            split_mode=args.split_mode,
            split_csv_path=args.split_csv,
            checkpoint_dir=checkpoint_dir,
            num_workers=args.num_workers
        )
