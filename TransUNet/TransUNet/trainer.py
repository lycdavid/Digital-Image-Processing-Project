import argparse
import csv
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms

from datasets.dataset_png import PNGSegmentationDataset, ToTensorResize, split_image_samples
from datasets.dataset_synapse import RandomGenerator
from utils import DiceLoss

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def _compute_binary_metrics(pred: torch.Tensor, label: torch.Tensor):
    """Binary metrics treating all-zero prediction & label as perfect."""
    pred_flat = pred.view(-1)
    label_flat = label.view(-1)
    tp = torch.sum((pred_flat == 1) & (label_flat == 1)).item()
    fp = torch.sum((pred_flat == 1) & (label_flat == 0)).item()
    fn = torch.sum((pred_flat == 0) & (label_flat == 1)).item()

    def _safe_div(num, den):
        return num / den if den > 0 else 0.0

    all_zero = (label_flat.sum().item() == 0) and (pred_flat.sum().item() == 0)
    dice = 1.0 if all_zero else _safe_div(2 * tp, 2 * tp + fp + fn)
    ppv = 1.0 if all_zero else _safe_div(tp, tp + fp)
    sensitivity = 1.0 if all_zero else _safe_div(tp, tp + fn)
    return {
        "dice": dice,
        "ppv": ppv,
        "sensitivity": sensitivity,
    }


def _safe_mean(values):
    if not values:
        return 0.0
    return float(np.mean(values))


def _resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.normpath(os.path.join(REPO_DIR, path_str))


def _resolve_dataset_path(path_str: str, dataset_root: str) -> str:
    if os.path.isabs(path_str):
        return os.path.normpath(path_str)
    if dataset_root:
        return os.path.normpath(os.path.join(dataset_root, path_str))
    return _resolve_path(path_str)


def _serialize_sample_path(path_str: str, dataset_root: str) -> str:
    normalized = os.path.normpath(path_str)
    if not dataset_root:
        return normalized
    try:
        dataset_root_norm = os.path.normpath(dataset_root)
        rel_path = os.path.relpath(normalized, dataset_root_norm)
    except ValueError:
        return normalized
    if rel_path.startswith(".."):
        return normalized
    return rel_path


def _infer_case_name(path_str: str) -> str:
    norm = os.path.normpath(path_str)
    parent = os.path.basename(os.path.dirname(norm))
    if parent:
        return parent
    stem, _ = os.path.splitext(os.path.basename(norm))
    return stem or "unknown_case"


def _load_split_from_csv(csv_path: str, dataset_root: str):
    target_path = _resolve_path(csv_path)
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Dataset split CSV not found: {target_path}")
    splits = {"train": [], "val": [], "test": []}
    with open(target_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split_name = row.get("split")
            if split_name not in splits:
                continue
            raw_image_path = row["image_path"]
            sample = {
                "case_name": row.get("case_name") or _infer_case_name(raw_image_path),
                "image": _resolve_dataset_path(raw_image_path, dataset_root),
                "mask": _resolve_dataset_path(row["mask_path"], dataset_root),
            }
            splits[split_name].append(sample)
    missing = [name for name, items in splits.items() if not items]
    if missing:
        raise RuntimeError(f"Missing split(s) {missing} in {target_path}")
    return splits["train"], splits["test"], splits["val"]


def _write_split_csv(csv_path: str, train_samples, val_samples, test_samples, dataset_root: str):
    target_path = _resolve_path(csv_path)
    csv_dir = os.path.dirname(target_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    with open(target_path, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["split", "case_name", "image_path", "mask_path"])
        for split_name, split_samples in [
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        ]:
            for sample in split_samples:
                image_path = _serialize_sample_path(sample["image"], dataset_root)
                mask_path = _serialize_sample_path(sample["mask"], dataset_root)
                writer_csv.writerow([split_name, sample["case_name"], image_path, mask_path])
    return target_path


def _evaluate_split(model, loader, epoch_num, split_name):
    model.eval()
    metrics_lists = {"dice": [], "ppv": [], "sensitivity": []}
    total_samples = 0
    with torch.no_grad():
        for sampled_batch in loader:
            image_batch, label_batch = sampled_batch["image"].cuda(), sampled_batch["label"].cuda()
            outputs = model(image_batch)
            preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
            for pred_single, label_single in zip(preds, label_batch):
                total_samples += 1
                metrics = _compute_binary_metrics(pred_single, label_single)
                for metric_name in metrics_lists:
                    metrics_lists[metric_name].append(metrics[metric_name])

    results = {metric: _safe_mean(values) for metric, values in metrics_lists.items()}

    logging.info(
        "%s epoch %d -> Dice: %.4f | PPV: %.4f | Sensitivity: %.4f | samples: %d",
        split_name,
        epoch_num + 1,
        results["dice"],
        results["ppv"],
        results["sensitivity"],
        total_samples,
    )
    model.train()
    results["total_samples"] = total_samples
    return results


def trainer_synapse(args, model, snapshot_path):
    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    if not os.path.isabs(args.root_path):
        args.root_path = os.path.normpath(os.path.join(REPO_DIR, args.root_path))
    dataset_root = args.root_path

    split_mode = getattr(args, "split_mode", "csv")
    split_csv_path = _resolve_path(getattr(args, "split_csv", "./splits.csv"))
    if split_mode == "csv":
        train_samples, test_samples, val_samples = _load_split_from_csv(split_csv_path, dataset_root)
        logging.info("Loaded dataset split from %s (root=%s)", split_csv_path, dataset_root)
    else:
        train_samples, test_samples, val_samples = split_image_samples(dataset_root, seed=args.seed)
        saved_split = _write_split_csv(split_csv_path, train_samples, val_samples, test_samples, dataset_root)
        logging.info("Randomly split dataset rooted at %s and saved to %s", dataset_root, saved_split)
    train_transform = transforms.Compose([RandomGenerator(output_size=[args.img_size, args.img_size])])
    eval_transform = transforms.Compose([ToTensorResize(output_size=(args.img_size, args.img_size))])

    db_train = PNGSegmentationDataset(samples=train_samples, transform=train_transform)
    db_val = PNGSegmentationDataset(samples=val_samples, transform=eval_transform)
    db_test = PNGSegmentationDataset(samples=test_samples, transform=eval_transform)

    logging.info(
        "Dataset split -> train samples: %d | test samples: %d | val samples: %d",
        len(train_samples),
        len(test_samples),
        len(val_samples),
    )
    logging.info(
        "Unique cases per split -> train: %d | test: %d | val: %d",
        len({s['case_name'] for s in train_samples}),
        len({s['case_name'] for s in test_samples}),
        len({s['case_name'] for s in val_samples}),
    )

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        db_train, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn
    )
    valloader = DataLoader(db_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    testloader = DataLoader(db_test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("%d iterations per epoch. %d max iterations ", len(trainloader), max_iterations)
    logging.info("Starting training for %d epochs", max_epoch)

    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        batch_bar = tqdm(
            trainloader,
            desc=f"Epoch {epoch_num + 1}/{max_epoch}",
            ncols=70,
            leave=False,
        )
        for i_batch, sampled_batch in enumerate(batch_bar):
            image_batch, label_batch = sampled_batch["image"], sampled_batch["label"]
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num = iter_num + 1

            logging.info("iteration %d : loss : %f, loss_ce: %f", iter_num, loss.item(), loss_ce.item())
            batch_bar.set_postfix(loss=loss.item(), lr=lr_)

        val_metrics = _evaluate_split(model, valloader, epoch_num, "val")
        test_metrics = _evaluate_split(model, testloader, epoch_num, "test")

        if val_metrics["dice"] > best_performance:
            best_performance = val_metrics["dice"]
            best_model_path = os.path.join(snapshot_path, "best_model.pth")
            torch.save(model.state_dict(), best_model_path)
            logging.info("save best model to %s", best_model_path)

    return "Training Finished!"
