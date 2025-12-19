import csv
import logging
import numpy as np
import torch
from PIL import Image
from functools import lru_cache
from functools import partial
from itertools import repeat
from multiprocessing import Pool
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset
from tqdm import tqdm


def load_image(filename):
    ext = splitext(filename)[1]
    if ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def unique_mask_values(idx, mask_dir, mask_suffix):
    mask_file = list(mask_dir.glob(idx + mask_suffix + '.*'))[0]
    mask = np.asarray(load_image(mask_file))
    if mask.ndim == 2:
        return np.unique(mask)
    elif mask.ndim == 3:
        mask = mask.reshape(-1, mask.shape[-1])
        return np.unique(mask, axis=0)
    else:
        raise ValueError(f'Loaded masks should have 2 or 3 dimensions, found {mask.ndim}')


class BasicDataset(Dataset):
    def __init__(self, images_dir: str, mask_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        self.images_dir = Path(images_dir)
        self.mask_dir = Path(mask_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        self.ids = [splitext(file)[0] for file in listdir(images_dir) if isfile(join(images_dir, file)) and not file.startswith('.')]
        if not self.ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.ids)} examples')
        logging.info('Scanning mask files to determine unique values')
        with Pool() as p:
            unique = list(tqdm(
                p.imap(partial(unique_mask_values, mask_dir=self.mask_dir, mask_suffix=self.mask_suffix), self.ids),
                total=len(self.ids)
            ))

        self.mask_values = list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))
        logging.info(f'Unique mask values: {self.mask_values}')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img = np.asarray(pil_img)

        if is_mask:
            mask = np.zeros((newH, newW), dtype=np.int64)
            for i, v in enumerate(mask_values):
                if img.ndim == 2:
                    mask[img == v] = i
                else:
                    mask[(img == v).all(-1)] = i

            return mask

        else:
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            else:
                img = img.transpose((2, 0, 1))

            if (img > 1).any():
                img = img / 255.0

            return img

    def __getitem__(self, idx):
        name = self.ids[idx]
        mask_file = list(self.mask_dir.glob(name + self.mask_suffix + '.*'))
        img_file = list(self.images_dir.glob(name + '.*'))

        assert len(img_file) == 1, f'Either no image or multiple images found for the ID {name}: {img_file}'
        assert len(mask_file) == 1, f'Either no mask or multiple masks found for the ID {name}: {mask_file}'
        mask = load_image(mask_file[0])
        img = load_image(img_file[0])

        assert img.size == mask.size, \
            f'Image and mask {name} should be the same size, but are {img.size} and {mask.size}'

        img = self.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }


class CarvanaDataset(BasicDataset):
    def __init__(self, images_dir, mask_dir, scale=1):
        super().__init__(images_dir, mask_dir, scale, mask_suffix='_mask')


def unique_values_from_mask_path(mask_path: Path):
    mask = np.asarray(load_image(mask_path))
    if mask.ndim == 2:
        return np.unique(mask)
    if mask.ndim == 3:
        mask = mask.reshape(-1, mask.shape[-1])
        return np.unique(mask, axis=0)
    raise ValueError(f'Loaded masks should have 2 or 3 dimensions, found {mask.ndim}')


def compute_mask_values(mask_paths):
    logging.info('Scanning mask files to determine unique values')
    with Pool() as p:
        unique = list(tqdm(
            p.imap(unique_values_from_mask_path, mask_paths),
            total=len(mask_paths)
        ))

    return list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))


class CTDataset(Dataset):
    """
    Dataset for nested folder structure:
    images under <root>/train/<case>/<idx>.png and masks under <root>/label/<case>/mask_<idx>.png
    """

    def __init__(self, root_dir: str, scale: float = 1.0):
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / 'train'
        self.mask_dir = self.root_dir / 'label'
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale

        if not self.images_dir.exists() or not self.mask_dir.exists():
            raise RuntimeError(f'Cannot find expected train/label folders under {self.root_dir}')

        self.ids = [
            path.relative_to(self.images_dir)
            for path in self.images_dir.rglob('*')
            if path.is_file() and not path.name.startswith('.') and path.suffix.lower() in ['.png', '.jpg', '.jpeg']
        ]
        if not self.ids:
            raise RuntimeError(f'No input file found in {self.images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.ids)} examples from {self.images_dir}')
        mask_paths = [self._mask_path(rel_path) for rel_path in self.ids]
        self.mask_values = compute_mask_values(mask_paths)
        logging.info(f'Unique mask values: {self.mask_values}')

    def __len__(self):
        return len(self.ids)

    def _mask_path(self, rel_path: Path) -> Path:
        return self.mask_dir / rel_path.parent / f'mask_{rel_path.name}'

    def __getitem__(self, idx):
        rel_path = self.ids[idx]
        img_path = self.images_dir / rel_path
        mask_path = self._mask_path(rel_path)

        if not mask_path.is_file():
            raise FileNotFoundError(f'Mask not found for {img_path} (expected {mask_path})')

        mask = load_image(mask_path)
        img = load_image(img_path)

        assert img.size == mask.size, \
            f'Image and mask {img_path} should be the same size, but are {img.size} and {mask.size}'

        img = BasicDataset.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = BasicDataset.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }

    def image_mask_relative_paths(self, idx):
        rel_path = self.ids[idx]
        img_path = self.images_dir / rel_path
        mask_path = self._mask_path(rel_path)
        return img_path.relative_to(self.root_dir), mask_path.relative_to(self.root_dir)


class CTSplitDataset(Dataset):
    """
    Dataset backed by a split CSV with columns: split,image_path,mask_path.
    Paths are interpreted relative to root_dir.
    """

    def __init__(self, root_dir: str, split: str, csv_path: str, scale: float = 1.0, mask_values=None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.scale = scale
        self.csv_path = Path(csv_path)

        if not self.csv_path.is_file():
            raise RuntimeError(f'Split CSV not found at {self.csv_path}')

        with open(self.csv_path, newline='') as csv_file:
            reader = csv.DictReader(csv_file)
            required_fields = {'split', 'image_path', 'mask_path'}
            if not required_fields.issubset(reader.fieldnames or []):
                raise RuntimeError(f'Split CSV must have headers {required_fields}, found {reader.fieldnames}')

            all_rows = list(reader)

        self.entries = []
        for row in all_rows:
            row_split = row.get('split')
            if row_split is None:
                continue
            if row_split.strip().lower() != split.lower():
                continue

            img_path = self.root_dir / row['image_path']
            mask_path = self.root_dir / row['mask_path']
            if not img_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f'Image or mask not found for CSV row: {row}')
            self.entries.append((img_path, mask_path))

        if not self.entries:
            raise RuntimeError(f'No entries found for split="{split}" in {self.csv_path}')

        mask_paths = [self.root_dir / row['mask_path'] for row in all_rows]
        self.mask_values = mask_values if mask_values is not None else compute_mask_values(mask_paths)
        logging.info(f'Loaded {len(self.entries)} items for split "{split}" from {self.csv_path}')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        img_path, mask_path = self.entries[idx]
        mask = load_image(mask_path)
        img = load_image(img_path)

        assert img.size == mask.size, \
            f'Image and mask {img_path} should be the same size, but are {img.size} and {mask.size}'

        img = BasicDataset.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = BasicDataset.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mask.copy()).long().contiguous()
        }
