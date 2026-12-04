"""Paired-image dataset, augmentation, and DataLoader construction for SVKF."""

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF


class PairRandomCrop(transforms.RandomCrop):
    def __call__(self, image, target):
        if self.padding is not None:
            image = TF.pad(image, self.padding, self.fill, self.padding_mode)
            target = TF.pad(target, self.padding, self.fill, self.padding_mode)
        if self.pad_if_needed and image.size[0] < self.size[1]:
            padding = (self.size[1] - image.size[0], 0)
            image = TF.pad(image, padding, self.fill, self.padding_mode)
            target = TF.pad(target, padding, self.fill, self.padding_mode)
        if self.pad_if_needed and image.size[1] < self.size[0]:
            padding = (0, self.size[0] - image.size[1])
            image = TF.pad(image, padding, self.fill, self.padding_mode)
            target = TF.pad(target, padding, self.fill, self.padding_mode)
        top, left, height, width = self.get_params(image, self.size)
        return (
            TF.crop(image, top, left, height, width),
            TF.crop(target, top, left, height, width),
        )


class PairCompose(transforms.Compose):
    def __call__(self, image, target):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class PairRandomHorizontalFlip(transforms.RandomHorizontalFlip):
    def __call__(self, image, target):
        if random.random() < self.p:
            return TF.hflip(image), TF.hflip(target)
        return image, target


class PairRandomVerticalFlip(transforms.RandomVerticalFlip):
    def __call__(self, image, target):
        if random.random() < self.p:
            return TF.vflip(image), TF.vflip(target)
        return image, target


class PairRandomRotation90:
    def __call__(self, image, target):
        if random.random() < 0.5:
            angle = random.choice([90, 180, 270])
            return TF.rotate(image, angle), TF.rotate(target, angle)
        return image, target


class PairToTensor(transforms.ToTensor):
    def __call__(self, image, target):
        return TF.to_tensor(image), TF.to_tensor(target)


class DehazeDataset(Dataset):
    def __init__(self, split_dir, transform=None, is_test=False):
        input_name = "low" if os.path.isdir(os.path.join(split_dir, "low")) else "hazy"
        self.input_dir = os.path.join(split_dir, input_name)
        self.target_dir = os.path.join(split_dir, "GT")
        if not os.path.exists(self.input_dir):
            raise FileNotFoundError(f"Missing input directory: {self.input_dir}")
        if not os.path.exists(self.target_dir):
            raise FileNotFoundError(f"Missing target directory: {self.target_dir}")
        self.image_list = sorted(os.listdir(self.input_dir))
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        name = self.image_list[index]
        image = Image.open(os.path.join(self.input_dir, name)).convert("RGB")
        target = Image.open(os.path.join(self.target_dir, name)).convert("RGB")
        if self.transform:
            image, target = self.transform(image, target)
        else:
            image, target = TF.to_tensor(image), TF.to_tensor(target)
        return (image, target, name) if self.is_test else (image, target)


def seed_worker(worker_id):
    del worker_id
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def build_dataloaders(cfg):
    augmentation = PairCompose([
        PairRandomCrop((cfg.image_size, cfg.image_size)),
        PairRandomHorizontalFlip(),
        PairRandomVerticalFlip(),
        PairRandomRotation90(),
        PairToTensor(),
    ])
    train_set = DehazeDataset(os.path.join(cfg.data_path, "Train"), augmentation)

    selection_dir = os.path.join(cfg.data_path, cfg.selection_split)
    if not os.path.isdir(selection_dir):
        selection_dir = os.path.join(cfg.data_path, cfg.selection_split.lower())
    selection_set = DehazeDataset(selection_dir, is_test=True)
    test_set = DehazeDataset(os.path.join(cfg.data_path, "Test"), is_test=True)
    if len(train_set) < cfg.batch_size or not len(selection_set) or not len(test_set):
        raise ValueError("Insufficient paired data")

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        pin_memory=cfg.device.type == "cuda",
        persistent_workers=cfg.workers > 0,
        worker_init_fn=seed_worker,
        drop_last=True,
    )
    selection_loader = DataLoader(
        selection_set,
        batch_size=1,
        num_workers=min(cfg.workers, 2),
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        num_workers=min(cfg.workers, 2),
        worker_init_fn=seed_worker,
    )
    return train_loader, selection_loader, test_loader
