"""Imagenette loaders with augmentation and normalization."""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import Imagenette

from .config import (
    DATA_ROOT,
    BATCH_SIZE,
    NUM_WORKERS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_datasets(size="320px"):
    train_ds = Imagenette(
        root=str(DATA_ROOT),
        split="train",
        size=size,
        download=True,
        transform=get_train_transform(),
    )
    val_ds = Imagenette(
        root=str(DATA_ROOT),
        split="val",
        size=size,
        download=True,
        transform=get_val_transform(),
    )
    return train_ds, val_ds


def get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, size="320px"):
    train_ds, val_ds = get_datasets(size=size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
