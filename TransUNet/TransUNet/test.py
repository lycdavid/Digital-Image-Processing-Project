import argparse
import csv
import logging
import os
import random
import sys

import numpy as np
from PIL import Image
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset_png import PNGSegmentationDataset, ToTensorResize
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling import VisionTransformer as ViT_seg

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT_CSV = "./splits.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="CTPNG", help="dataset name")
parser.add_argument("--root_path", type=str, default="../数据集", help="root dir for data")
parser.add_argument("--num_classes", type=int, default=2, help="number of output channels")
parser.add_argument("--max_iterations", type=int, default=30000, help="maximum iteration count (used for run name)")
parser.add_argument("--max_epochs", type=int, default=200, help="maximum epoch number used in training")
parser.add_argument("--batch_size", type=int, default=8, help="batch size per gpu (used for run name)")
parser.add_argument("--base_lr", type=float, default=0.01, help="learning rate used during training (for run name)")
parser.add_argument("--img_size", type=int, default=512, help="input patch size")
parser.add_argument("--seed", type=int, default=1234, help="random seed")
parser.add_argument("--n_skip", type=int, default=3, help="number of skip connections")
parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16", help="ViT model name")
parser.add_argument("--vit_patches_size", type=int, default=16, help="patch size for ViT")
parser.add_argument(
    "--split_csv",
    type=str,
    default=DEFAULT_SPLIT_CSV,
    help="path to dataset_split.csv (defaults to ./splits.csv)",
)
parser.add_argument("--output_csv", type=str, default=None, help="where to save aggregated test metrics")
parser.add_argument("--deterministic", type=int, default=1, help="whether to enforce deterministic behavior")
parser.add_argument(
    "--phase",
    "--phase_arg",
    dest="phase",
    type=str,
    default="test",
    choices=["train", "val", "test"],
    help="phase_arg controlling which split from splits.csv to evaluate",
)
parser.add_argument(
    "--visualize",
    default=True,
    help="enable qualitative visualization across train/val/test splits",
)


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


def _infer_case_name(path_str: str) -> str:
    norm = os.path.normpath(path_str)
    parent = os.path.basename(os.path.dirname(norm))
    if parent:
        return parent
    stem, _ = os.path.splitext(os.path.basename(norm))
    return stem or "unknown_case"


def _read_split_samples(split_csv: str, dataset_root: str):
    splits = {"train": [], "val": [], "test": []}
    with open(split_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split_name = row.get("split")
            if split_name not in splits:
                continue
            image_path = _resolve_dataset_path(row["image_path"], dataset_root)
            mask_path = _resolve_dataset_path(row["mask_path"], dataset_root)
            case_name = row.get("case_name") or _infer_case_name(row["image_path"])
            splits[split_name].append({"case_name": case_name, "image": image_path, "mask": mask_path})
    for split_name, samples in splits.items():
        if not samples:
            raise RuntimeError(f"No {split_name} samples found in {split_csv}")
    return splits


def _compute_binary_metrics(pred: torch.Tensor, label: torch.Tensor):
    pred = pred.view(-1)
    label = label.view(-1)
    tp = torch.sum((pred == 1) & (label == 1)).item()
    fp = torch.sum((pred == 1) & (label == 0)).item()
    fn = torch.sum((pred == 0) & (label == 1)).item()
    total = pred.numel()
    tn = total - tp - fp - fn

    def _safe_div(num, den):
        return num / den if den > 0 else 0.0

    all_zero = (label.sum().item() == 0) and (pred.sum().item() == 0)

    dice = 1.0 if all_zero else _safe_div(2 * tp, 2 * tp + fp + fn)
    ppv = 1.0 if all_zero else _safe_div(tp, tp + fp)
    sensitivity = 1.0 if all_zero else _safe_div(tp, tp + fn)
    recall = sensitivity
    iou = 1.0 if all_zero else _safe_div(tp, tp + fp + fn)
    specificity = _safe_div(tn, tn + fp)
    accuracy = _safe_div(tp + tn, total)
    f1 = 1.0 if all_zero else _safe_div(2 * tp, 2 * tp + fp + fn)

    return {
        "dice": dice,
        "ppv": ppv,
        "sensitivity": sensitivity,
        "iou": iou,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1": f1,
        "recall": recall,
    }


def _evaluate_model(model, loader):
    metric_lists = {
        k: []
        for k in ["dice", "ppv", "sensitivity", "iou", "specificity", "accuracy", "f1", "recall"]
    }
    total_samples = 0
    model.eval()
    with torch.no_grad():
        for sampled_batch in tqdm(loader, desc="Testing", ncols=70):
            image_batch = sampled_batch["image"].cuda()
            label_batch = sampled_batch["label"].cuda()
            outputs = model(image_batch)
            preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
            for pred_single, label_single in zip(preds, label_batch):
                total_samples += 1
                metrics = _compute_binary_metrics(pred_single, label_single)
                for key in metric_lists:
                    metric_lists[key].append(metrics[key])
    aggregated = {}
    for key, values in metric_lists.items():
        if values:
            aggregated[f"{key}_mean"] = float(np.mean(values))
            aggregated[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        else:
            aggregated[f"{key}_mean"] = 0.0
            aggregated[f"{key}_std"] = 0.0
    aggregated["num_samples"] = total_samples
    return aggregated


def _save_results_csv(csv_path: str, metrics: dict):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std"])
        for key in ["dice", "ppv", "sensitivity", "iou", "specificity", "accuracy", "f1", "recall"]:
            writer.writerow([key, metrics[f"{key}_mean"], metrics[f"{key}_std"]])
        writer.writerow(["num_samples", metrics["num_samples"], ""])


def _build_loader(samples, img_size, batch_size):
    transform = ToTensorResize(output_size=(img_size, img_size))
    dataset = PNGSegmentationDataset(samples=samples, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)


def _load_raw_image(image_path, target_hw):
    image = Image.open(image_path).convert("L")
    if image.size != (target_hw[1], target_hw[0]):
        image = image.resize((target_hw[1], target_hw[0]), Image.BILINEAR)
    arr = np.array(image, dtype=np.float32) / 255.0
    return arr


def _record_sample(image_tensor, label_tensor, pred_tensor, metrics, image_path):
    label_np = label_tensor.detach().cpu().numpy().astype(np.float32)
    pred_np = pred_tensor.detach().cpu().numpy().astype(np.float32)
    raw_image = _load_raw_image(image_path, label_np.shape)
    return {
        "image": raw_image,
        "label": label_np,
        "pred": pred_np,
        "metrics": {"dice": metrics["dice"]},
        "has_fg": bool((label_np > 0.5).any()),
    }


def _gather_visualization_samples(model, split_samples, img_size, batch_size):
    selections = {split: {"best": None, "mid": None} for split in ["train", "val", "test"]}
    background_sample = None
    lower, upper = 0.8, 0.9
    model.eval()
    with torch.no_grad():
        for split_name in ["train", "val", "test"]:
            loader = _build_loader(split_samples[split_name], img_size, batch_size)
            for batch in loader:
                image_batch = batch["image"].cuda()
                label_batch = batch["label"].cuda()
                image_paths = batch["image_path"]
                outputs = model(image_batch)
                preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
                for idx in range(image_batch.shape[0]):
                    metrics = _compute_binary_metrics(preds[idx], label_batch[idx])
                    sample = _record_sample(
                        image_batch[idx], label_batch[idx], preds[idx], metrics, image_paths[idx]
                    )
                    dice_val = metrics["dice"]
                    entry = selections[split_name]
                    if sample["has_fg"]:
                        if entry["best"] is None or dice_val > entry["best"]["metrics"]["dice"]:
                            entry["best"] = sample
                    if sample["has_fg"] and lower <= dice_val <= upper:
                        mid = entry["mid"]
                        if mid is None or abs(dice_val - 0.85) < abs(mid["metrics"]["dice"] - 0.85):
                            entry["mid"] = sample
                    if (
                        background_sample is None
                        and dice_val == 1.0
                        and sample["label"].sum() == 0
                        and sample["pred"].sum() == 0
                    ):
                        background_sample = sample
            if selections[split_name]["best"] is None:
                raise RuntimeError(f"No foreground samples found for {split_name} split")
            if selections[split_name]["mid"] is None:
                selections[split_name]["mid"] = selections[split_name]["best"]
    if background_sample is None:
        raise RuntimeError("No background patch (all-zero label/pred) found for visualization")
    return selections, background_sample


def _overlay_image(image, mask):
    base = np.stack([image, image, image], axis=-1)
    overlay = base.copy()
    color = np.array([0.8, 0.1, 0.1], dtype=np.float32)
    alpha = 0.6
    mask_bool = mask > 0.5
    overlay[mask_bool] = (1 - alpha) * overlay[mask_bool] + alpha * color
    return np.clip(overlay, 0.0, 1.0)


def _save_visualization_grid(selections, background_sample, output_path):
    import matplotlib.pyplot as plt

    slots = [
        ("train", "best", "train best"),
        ("train", "mid", "train 0.8-0.9"),
        ("val", "best", "val best"),
        ("val", "mid", "val 0.8-0.9"),
        ("test", "best", "test best"),
        ("test", "mid", "test 0.8-0.9"),
    ]
    fig, axes = plt.subplots(3, 7, figsize=(21, 9))
    fig.suptitle(
        "TransUnet Prediction (row1) vs. Label (row2) vs. Original+GT (row3)",
        fontsize=12,
    )

    def _plot_column(col_idx, sample, title, dice_val=None):
        if sample is None:
            for row in range(3):
                axes[row, col_idx].axis("off")
            axes[0, col_idx].set_title(title)
            return
        overlay = _overlay_image(sample["image"], sample["label"])
        header = f"{title}\nDice={dice_val:.3f}" if dice_val is not None else title
        axes[0, col_idx].imshow(sample["pred"], cmap="gray", vmin=0, vmax=1)
        axes[0, col_idx].set_title(header)
        axes[1, col_idx].imshow(sample["label"], cmap="gray", vmin=0, vmax=1)
        axes[1, col_idx].set_title("Label")
        axes[2, col_idx].imshow(overlay)
        axes[2, col_idx].set_title("Original + GT overlay")
        for row in range(3):
            axes[row, col_idx].axis("off")

    for idx, (split_name, sample_type, label) in enumerate(slots):
        sample = selections[split_name][sample_type]
        _plot_column(idx, sample, label, sample["metrics"]["dice"])

    _plot_column(6, background_sample, "background", 1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    args = parser.parse_args()

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        "CTPNG": {
            "root_path": "../数据集",
            "num_classes": 2,
        },
    }
    if args.dataset not in dataset_config:
        raise ValueError(f"Unsupported dataset {args.dataset}")
    args.root_path = dataset_config[args.dataset]["root_path"]
    if not os.path.isabs(args.root_path):
        args.root_path = os.path.normpath(os.path.join(REPO_DIR, args.root_path))
    args.num_classes = dataset_config[args.dataset]["num_classes"]
    args.is_pretrain = True

    args.exp = "TU_" + args.dataset + str(args.img_size)
    run_name = "{}/{}".format(args.exp, "TU")
    run_name = run_name + "_pretrain" if args.is_pretrain else run_name
    run_name += "_" + args.vit_name
    run_name = run_name + "_skip" + str(args.n_skip)
    run_name = run_name + "_vitpatch" + str(args.vit_patches_size) if args.vit_patches_size != 16 else run_name
    run_name = run_name + "_" + str(args.max_iterations)[0:2] + "k" if args.max_iterations != 30000 else run_name
    run_name = run_name + "_epo" + str(args.max_epochs) if args.max_epochs != 30 else run_name
    run_name = run_name + "_bs" + str(args.batch_size)
    run_name = run_name + "_lr" + str(args.base_lr) if args.base_lr != 0.01 else run_name
    run_name = run_name + "_" + str(args.img_size)
    run_name = run_name + "_s" + str(args.seed) if args.seed != 1234 else run_name

    snapshot_path = os.path.join(REPO_DIR, "model", run_name)
    if not os.path.isdir(snapshot_path):
        raise FileNotFoundError(f"Snapshot path {snapshot_path} not found")

    split_csv = _resolve_path(args.split_csv)
    if not os.path.exists(split_csv):
        raise FileNotFoundError(f"Dataset split file not found: {split_csv}")
    split_samples = _read_split_samples(split_csv, args.root_path)
    if args.phase not in split_samples:
        raise ValueError(f"Unsupported phase {args.phase}")
    phase_samples = split_samples[args.phase]
    phase_loader = _build_loader(phase_samples, args.img_size, args.batch_size)

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (
            int(args.img_size / args.vit_patches_size),
            int(args.img_size / args.vit_patches_size),
        )
    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()

    snapshot = os.path.join(snapshot_path, "best_model.pth")
    if not os.path.exists(snapshot):
        fallback = os.path.join(snapshot_path, "epoch_" + str(args.max_epochs - 1) + ".pth")
        if not os.path.exists(fallback):
            raise FileNotFoundError(f"Cannot find model weights in {snapshot_path}")
        snapshot = fallback
    net.load_state_dict(torch.load(snapshot))

    log_path = os.path.join(snapshot_path, "test_metrics.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info("Loaded weights from %s", snapshot)
    logging.info("Loaded %d %s samples from %s", len(phase_samples), args.phase, split_csv)

    metrics = _evaluate_model(net, phase_loader)
    logging.info("%s samples evaluated: %d", args.phase.capitalize(), metrics["num_samples"])
    logging.info(
        "Primary metrics -> Dice: %.4f ± %.4f | PPV: %.4f ± %.4f | Sensitivity: %.4f ± %.4f",
        metrics["dice_mean"],
        metrics["dice_std"],
        metrics["ppv_mean"],
        metrics["ppv_std"],
        metrics["sensitivity_mean"],
        metrics["sensitivity_std"],
    )
    logging.info(
        "Additional metrics -> IoU: %.4f ± %.4f | Specificity: %.4f ± %.4f | Accuracy: %.4f ± %.4f | F1: %.4f ± %.4f | Recall: %.4f ± %.4f",
        metrics["iou_mean"],
        metrics["iou_std"],
        metrics["specificity_mean"],
        metrics["specificity_std"],
        metrics["accuracy_mean"],
        metrics["accuracy_std"],
        metrics["f1_mean"],
        metrics["f1_std"],
        metrics["recall_mean"],
        metrics["recall_std"],
    )

    output_csv = args.output_csv or os.path.join(snapshot_path, "final_test_metrics.csv")
    _save_results_csv(output_csv, metrics)
    logging.info("Saved aggregated %s metrics to %s", args.phase, output_csv)

    if args.visualize:
        vis_path = os.path.join(snapshot_path, "qualitative_grid.png")
        selections, background_sample = _gather_visualization_samples(
            net, split_samples, args.img_size, args.batch_size
        )
        _save_visualization_grid(selections, background_sample, vis_path)
        logging.info("Saved qualitative visualization to %s", vis_path)
