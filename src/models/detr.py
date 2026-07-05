from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import DetrForObjectDetection, DetrConfig

try:
    from peft import get_peft_model, LoraConfig, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("Warning: peft not installed. LoRA unavailable.")


class DETRModel(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.use_lora = cfg.get("use_lora", True) and PEFT_AVAILABLE

        # Load pretrained DETR
        self.model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        if self.use_lora:
            lora_config = LoraConfig(
                r=cfg.get("lora_r", 8),
                lora_alpha=cfg.get("lora_alpha", 16),
                lora_dropout=cfg.get("lora_dropout", 0.1),
                target_modules=cfg.get(
                    "lora_target_modules",
                    ["q_proj", "v_proj", "k_proj", "out_proj"]
                ),
                bias="none",modules_to_save=["class_labels_classifier", "bbox_predictor"]
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict]] = None,
    ):
        if self.training and targets is not None:
            # DETR expects labels as list of dicts with 'class_labels' and 'boxes' (cxcywh normalized)
            detr_targets = []
            for t in targets:
                boxes = t["boxes"]  # [N, 4] xyxy absolute
                labels = t["labels"]
                h, w = images.shape[-2], images.shape[-1]

                # Convert xyxy absolute -> cxcywh normalized
                if boxes.shape[0] > 0:
                    cx = (boxes[:, 0] + boxes[:, 2]) / 2 / w
                    cy = (boxes[:, 1] + boxes[:, 3]) / 2 / h
                    bw = (boxes[:, 2] - boxes[:, 0]) / w
                    bh = (boxes[:, 3] - boxes[:, 1]) / h
                    boxes_norm = torch.stack([cx, cy, bw, bh], dim=-1)
                else:
                    boxes_norm = torch.zeros((0, 4), device=boxes.device)

                detr_targets.append({
                    "class_labels": labels,
                    "boxes": boxes_norm,
                })

            outputs = self.model(
                pixel_values=images,
                labels=detr_targets,
            )
            return {
                "loss": outputs.loss,
                "loss_ce": outputs.loss_dict.get("loss_ce", torch.tensor(0.0)),
                "loss_bbox": outputs.loss_dict.get("loss_bbox", torch.tensor(0.0)),
                "loss_giou": outputs.loss_dict.get("loss_giou", torch.tensor(0.0)),
            }
        else:
            outputs = self.model(pixel_values=images)
            # HF returns a single ModelOutput for the whole batch (logits +
            # pred_boxes in normalized cxcywh), not a per-image list like
            # torchvision models. Convert to the same list[dict] format
            # ("boxes"/"labels"/"scores") that run_evaluation expects.
            h, w = images.shape[-2], images.shape[-1]
            probs = outputs.logits.softmax(-1)[..., :-1]  # drop "no object" class
            scores, labels = probs.max(-1)

            boxes_cxcywh = outputs.pred_boxes  # [B, Q, 4] normalized
            cx, cy, bw, bh = boxes_cxcywh.unbind(-1)
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)

            results = []
            for b in range(images.shape[0]):
                results.append({
                    "boxes": boxes_xyxy[b],
                    "scores": scores[b],
                    "labels": labels[b] + 1,  # keep 1-indexed, like other models
                })
            return results

    def get_optimizer(self):
        # Separate LR for backbone vs transformer
        backbone_params = []
        transformer_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                transformer_params.append(param)

        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": self.cfg.get("lr_backbone", 1e-5)},
                {"params": transformer_params, "lr": self.cfg.get("lr", 1e-4)},
            ],
            weight_decay=self.cfg.get("weight_decay", 1e-4),
        )

    def get_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg["epochs"],
        )