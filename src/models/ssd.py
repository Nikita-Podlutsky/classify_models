from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection._utils import retrieve_out_channels


def build_ssd(num_classes: int, pretrained: bool = True):
    """
    Build SSD300 with VGG16 backbone.
    """
    model = ssd300_vgg16(
        weights="DEFAULT" if pretrained else None,
        weights_backbone="DEFAULT" if pretrained else None,
    )

    # Replace classification head
    in_channels = retrieve_out_channels(model.backbone, (300, 300))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes + 1,  # +1 background
    )

    return model


class SSDModel(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.model = build_ssd(
            num_classes=num_classes,
            pretrained=cfg.get("pretrained", True),
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict]] = None,
    ):
        image_list = [img for img in images]

        if self.training and targets is not None:
            tv_targets = []
            for t in targets:
                tv_targets.append({
                    "boxes": t["boxes"],
                    "labels": t["labels"] + 1,
                })
            return self.model(image_list, tv_targets)
        else:
            return self.model(image_list)

    def get_optimizer(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.SGD(
            params,
            lr=self.cfg["lr"],
            momentum=self.cfg["momentum"],
            weight_decay=self.cfg["weight_decay"],
        )

    def get_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg["epochs"],
        )
