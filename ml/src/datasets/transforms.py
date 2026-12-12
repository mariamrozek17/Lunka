"""Medically valid image preprocessing, aspect-ratio padding, and augmentation transforms."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torchvision
import torchxrayvision as xrv
from albumentations.pytorch import ToTensorV2
from PIL import Image

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Medically invalid augmentations strictly prohibited in chest radiograph pipelines.
FORBIDDEN_AUGMENTATION_TYPES: tuple[type[A.BasicTransform], ...] = (
    A.VerticalFlip,
    A.HorizontalFlip,
    A.RandomRotate90,
    A.Transpose,
    A.RandomResizedCrop,
    A.ColorJitter,
    A.InvertImg,
)


def build_train_transforms(image_size: int = 224, use_clahe: bool = False) -> A.Compose:
    """Build medically valid Albumentations training pipeline for 224x224 CXRs."""
    ops: list[A.BasicTransform] = []
    if use_clahe:
        ops.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))

    ops.extend(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
            ),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.05, 0.05),
                rotate=(-10.0, 10.0),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5,
            ),
            A.GaussNoise(std_range=(0.01, 0.03), per_channel=False, p=0.25),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops)


def build_eval_transforms(image_size: int = 224, use_clahe: bool = False) -> A.Compose:
    """Build deterministic aspect-ratio-preserving evaluation pipeline for custom timm models."""
    ops: list[A.BasicTransform] = []
    if use_clahe:
        ops.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))

    ops.extend(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(ops)


def load_grayscale_as_rgb(image_path: str | Path) -> np.ndarray:
    """Decode an 8/16-bit PNG or JPEG radiograph into a [H, W, 3] uint8 RGB-stacked array."""
    with Image.open(image_path) as img:
        gray = img.convert("L")
        arr = np.asarray(gray, dtype=np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def preprocess_for_xrv(gray_img: np.ndarray, image_size: int = 224) -> torch.Tensor:
    """Preprocess an image into TorchXRayVision's native [-1024, 1024] [1, H, W] tensor."""
    if gray_img.ndim == 3:
        single_channel = gray_img[:, :, 0]
    elif gray_img.ndim == 2:
        single_channel = gray_img
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {gray_img.shape}")

    normalized = xrv.datasets.normalize(single_channel.astype(np.float32), maxval=255.0)
    chw = normalized[None, :, :]
    xrv_transform = torchvision.transforms.Compose(
        [
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(image_size),
        ]
    )
    resized = xrv_transform(chw)
    return torch.from_numpy(np.ascontiguousarray(resized)).float()
