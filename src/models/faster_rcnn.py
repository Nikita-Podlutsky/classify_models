from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator


def build_faster_rcnn(num_classes: int, pretrained: bool = True) -> FasterRCNN:
    """
    Build Faster R-CNN with MobileNetV3-Large-FPN backbone.
    num_classes includes background (so VOC = 20 + 1 = 21).
    """
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT" if pretrained else None,
        weights_backbone="DEFAULT" if pretrained else None,
    )

    # Replace classifier head for custom num_classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)

    return model


class FasterRCNNModel(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.model = build_faster_rcnn(
            num_classes=num_classes,
            pretrained=cfg.get("pretrained", True),
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict]] = None,
    ):
        """
        Training: returns dict of losses.
        Inference: returns list of predictions.
        """
        # torchvision detection models expect list of tensors
        image_list = [img for img in images]

        if self.training and targets is not None:
            # convert targets to torchvision format
            tv_targets = []
            for t in targets:
                tv_targets.append({
                    "boxes": t["boxes"],
                    "labels": t["labels"] + 1,  # +1 for background class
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
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.cfg["lr_step_size"],
            gamma=self.cfg["lr_gamma"],
        )