import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, random_split


VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(VOC_CLASSES)}


class VOCDataset(Dataset):
    """Pascal VOC dataset for object detection."""

    def __init__(
        self,
        root: str,
        img_size: int = 640,
        transforms=None,
        split: str = "train",
    ):
        self.root = Path(root)
        self.img_size = img_size
        self.transforms = transforms
        self.split = split

        self.images_dir = self.root / "JPEGImages"
        self.annotations_dir = self.root / "Annotations"

        # Load image list
        split_file = self.root / "ImageSets" / "Main" / f"{split}.txt"
        if split_file.exists():
            with open(split_file) as f:
                self.image_ids = [line.strip() for line in f if line.strip()]
        else:
            # fallback: all annotations
            self.image_ids = [
                p.stem for p in self.annotations_dir.glob("*.xml")
            ]

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        img_id = self.image_ids[idx]

        # Load image
        img_path = self.images_dir / f"{img_id}.jpg"
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Parse annotation
        ann_path = self.annotations_dir / f"{img_id}.xml"
        boxes, labels = self._parse_annotation(ann_path)

        # Apply transforms
        if self.transforms:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                labels=labels,
            )
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.long)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.long)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
        }

        return image, target

    def _parse_annotation(
        self, ann_path: Path
    ) -> Tuple[List[List[float]], List[int]]:
        tree = ET.parse(ann_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):
            name = obj.find("name").text.lower().strip()
            if name not in CLASS_TO_IDX:
                continue

            difficult = obj.find("difficult")
            if difficult is not None and int(difficult.text) == 1:
                continue

            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_IDX[name])

        return boxes, labels


def get_transforms(img_size: int, train: bool = True):
    """Get albumentations transforms."""
    if train:
        return A.Compose(
            [
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5
                ),
                A.GaussNoise(p=0.2),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["labels"],
                min_visibility=0.3,
            ),
        )
    else:
        return A.Compose(
            [
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                ),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["labels"],
            ),
        )


def collate_fn(batch):
    """Custom collate for variable number of boxes."""
    images, targets = zip(*batch)
    images = torch.stack(images)
    return images, list(targets)


def get_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test dataloaders from config."""
    ds_cfg = cfg["dataset"]
    train_cfg = cfg["training"]

    
    full_train_dataset = VOCDataset(
        root=ds_cfg["root"],
        img_size=ds_cfg["img_size"],
        transforms=get_transforms(ds_cfg["img_size"], train=True),
        split="train",
    )
    val_dataset = VOCDataset(
        root=ds_cfg["root"],
        img_size=ds_cfg["img_size"],
        transforms=get_transforms(ds_cfg["img_size"], train=False),
        split="val",
    )

    
    n_total = len(full_train_dataset)
    n_test = max(1, int(0.1 * n_total))
    n_train = n_total - n_test
    train_dataset, test_dataset = random_split(
        full_train_dataset,
        [n_train, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    # IMPORTANT: random_split() returns two Subset objects that both wrap the
    # *same* underlying full_train_dataset instance. Setting
    # `test_dataset.dataset.transforms = ...` here used to mutate that shared
    # object, which silently overwrote train_dataset's transforms too (both
    # train and "test" ended up using eval-only transforms, disabling
    # augmentation for training). Give test_dataset its own dataset instance
    # instead, so train_dataset keeps its training-time augmentations.
    test_dataset_obj = copy.deepcopy(full_train_dataset)
    test_dataset_obj.transforms = get_transforms(ds_cfg["img_size"], train=False)
    test_dataset.dataset = test_dataset_obj

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader
