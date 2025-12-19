import os

import cv2
import numpy as np
import torch
import torch.utils.data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None, pairs=None, force_gray=False):
        """
        Args:
            img_ids (list): Image ids. Ignored when `pairs` is provided.
            img_dir: Image file directory.
            mask_dir: Mask file directory.
            img_ext (str): Image file extension.
            mask_ext (str): Mask file extension.
            num_classes (int): Number of classes.
            transform (Compose, optional): Compose transforms of albumentations. Defaults to None.
            pairs (list, optional): List of tuples (img_path, mask_path) for datasets
                where images/masks live in arbitrary folders.
            force_gray (bool): If True, load images as single-channel and expand to shape HxWx1.
        
        Note:
            Make sure to put the files as the following structure:
            <dataset name>
            ├── images
            |   ├── 0a7e06.jpg
            │   ├── 0aab0a.jpg
            │   ├── 0b1761.jpg
            │   ├── ...
            |
            └── masks
                ├── 0
                |   ├── 0a7e06.png
                |   ├── 0aab0a.png
                |   ├── 0b1761.png
                |   ├── ...
                |
                ├── 1
                |   ├── 0a7e06.png
                |   ├── 0aab0a.png
                |   ├── 0b1761.png
                |   ├── ...
                ...
        """
        self.img_ids = img_ids or []
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform
        self.pairs = pairs
        self.force_gray = force_gray

    def __len__(self):
        return len(self.pairs) if self.pairs is not None else len(self.img_ids)

    def __getitem__(self, idx):
        if self.pairs is not None:
            img_path, mask_path = self.pairs[idx]
            img_id = os.path.splitext(os.path.basename(img_path))[0]
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if self.force_gray else cv2.IMREAD_COLOR)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)[..., None]
        else:
            img_id = self.img_ids[idx]
            img = cv2.imread(os.path.join(self.img_dir, img_id + self.img_ext), cv2.IMREAD_GRAYSCALE if self.force_gray else cv2.IMREAD_COLOR)

            mask = []
            for i in range(self.num_classes):
                mask.append(cv2.imread(os.path.join(self.mask_dir, str(i),
                            img_id + self.mask_ext), cv2.IMREAD_GRAYSCALE)[..., None])
            mask = np.dstack(mask)

        img_label = img_path if self.pairs is not None else os.path.join(self.img_dir, img_id + self.img_ext)
        mask_label = mask_path if self.pairs is not None else os.path.join(self.mask_dir, img_id + self.mask_ext)

        if img is None or mask is None:
            raise RuntimeError(f"Failed to read image or mask for index {idx}. Image: {img_label}, Mask: {mask_label}")

        if self.force_gray and img.ndim == 2:
            img = img[..., None]

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)
        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)

        if mask.max()<1:
            mask[mask>0] = 1.0

        return img, mask, {'img_id': img_id, 'img_path': img_path if self.pairs is not None else os.path.join(self.img_dir, img_id + self.img_ext), 'mask_path': mask_path if self.pairs is not None else os.path.join(self.mask_dir, img_id + self.mask_ext)}
