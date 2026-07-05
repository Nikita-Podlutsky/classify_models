from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain, DetBenchPredict
    from effdet.config.model_config import efficientdet_model_param_dict
    EFFDET_AVAILABLE = True
except ImportError:
    EFFDET_AVAILABLE = False
    print("Warning: effdet not installed. EfficientDet unavailable.")


class EfficientDetModel(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        if not EFFDET_AVAILABLE:
            raise ImportError("Install effdet: pip install effdet")

        self.cfg = cfg
        self.num_classes = num_classes
        compound_coef = cfg.get("compound_coef", 0)

        config = get_efficientdet_config(f"tf_efficientdet_d{compound_coef}")
        config.num_classes = num_classes
        config.image_size = [640, 640]

        net = EfficientDet(config, pretrained_backbone=cfg.get("pretrained", True))

        self.train_model = DetBenchTrain(net, create_labeler=True)
        self.predict_model = DetBenchPredict(net)

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict]] = None,
    ):
        if self.training and targets is not None:
            # effdet (DetBenchTrain) expects target as a DICT with keys
            # "bbox" and "cls", each a LIST of per-image tensors -- not a
            # single padded tensor. Boxes must be in [y1, x1, y2, x2] order
            # (effdet/anchors.py uses yxyx internally), not xyxy.
            boxes_list = []
            classes_list = []
            for t in targets:
                boxes = t["boxes"]
                if boxes.shape[0] > 0:
                    boxes_yxyx = boxes[:, [1, 0, 3, 2]]
                else:
                    boxes_yxyx = boxes.new_zeros((0, 4))
                boxes_list.append(boxes_yxyx)
                classes_list.append(t["labels"].float() + 1)  # 0 = background

            target = {"bbox": boxes_list, "cls": classes_list}
            output = self.train_model(images, target)
            return {
                "loss": output["loss"],
                "cls_loss": output["class_loss"],
                "box_loss": output["box_loss"],
            }
        else:
            # predict_model returns a tensor [B, max_det, 6]:
            # columns = [x1, y1, x2, y2, score, class] (class 0 = background/pad)
            detections = self.predict_model(images)
            results = []
            for det in detections:
                labels = det[:, 5].long()
                keep = labels > 0
                results.append({
                    "boxes": det[keep, :4],
                    "scores": det[keep, 4],
                    "labels": labels[keep],
                })
            return results

    def get_optimizer(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=self.cfg["lr"],
            weight_decay=self.cfg["weight_decay"],
        )

    def get_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg["epochs"],
        )