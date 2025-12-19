import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

"""
Dataset utilities for loading 512x512 PNG images and corresponding masks stored as:
    base_dir/train/<case_id>/*.png        # images
    base_dir/label/<case_id>/mask_*.png   # masks
"""


def _collect_sample_meta(
    base_dir: str,
    image_dir_name: str = "train",
    label_dir_name: str = "label",
) -> List[Dict[str, str]]:
    """Return a list of dictionaries describing every (image, mask) pair."""
    image_root = os.path.join(base_dir, image_dir_name)
    case_ids = [d for d in os.listdir(image_root) if os.path.isdir(os.path.join(image_root, d))]
    samples: List[Dict[str, str]] = []
    for case_id in sorted(case_ids):
        image_dir = os.path.join(image_root, case_id)
        label_dir = os.path.join(base_dir, label_dir_name, case_id)
        if not os.path.isdir(label_dir):
            continue
        for image_name in sorted(os.listdir(image_dir)):
            if not image_name.lower().endswith(".png"):
                continue
            image_path = os.path.join(image_dir, image_name)
            mask_name = f"mask_{os.path.splitext(image_name)[0]}.png"
            mask_path = os.path.join(label_dir, mask_name)
            if not os.path.exists(mask_path):
                continue
            samples.append({"image": image_path, "mask": mask_path, "case_name": case_id})
    if not samples:
        raise RuntimeError(f"No PNG pairs found under {base_dir}")
    return samples


def split_image_samples(
    base_dir: str,
    seed: int = 0,
    train_ratio: float = 0.7,
    test_ratio: float = 0.2,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Split all images (instead of per-case) using a 7:1:2 ratio for train:test:val.
    Returns three lists of sample metadata dictionaries.
    """
    samples = _collect_sample_meta(base_dir)
    rng = random.Random(seed)
    rng.shuffle(samples)
    total = len(samples)
    train_end = int(total * train_ratio)
    test_end = train_end + int(total * test_ratio)
    train_samples = samples[:train_end]
    test_samples = samples[train_end:test_end]
    val_samples = samples[test_end:]
    return train_samples, test_samples, val_samples


class PNGSegmentationDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, str]],
        transform=None,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.samples = list(samples)
        if len(self.samples) == 0:
            raise RuntimeError("PNGSegmentationDataset received an empty sample list")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample_meta = self.samples[index]
        image = np.array(Image.open(sample_meta["image"]).convert("L"), dtype=np.float32) / 255.0
        label = np.array(Image.open(sample_meta["mask"]).convert("L"), dtype=np.float32)
        label = (label > 0).astype(np.uint8)
        sample = {"image": image, "label": label}
        if self.transform:
            sample = self.transform(sample)
        sample["case_name"] = sample_meta["case_name"]
        sample["image_path"] = sample_meta["image"]
        sample["mask_path"] = sample_meta["mask"]
        return sample


class ToTensorResize(object):
    """Resize (if needed) and convert numpy arrays to torch tensors."""

    def __init__(self, output_size: Tuple[int, int]):
        self.output_size = output_size

    def __call__(self, sample):
        import scipy.ndimage as ndimage

        image, label = sample["image"], sample["label"]
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = ndimage.zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
            label = ndimage.zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32)).long()
        return {"image": image, "label": label}
