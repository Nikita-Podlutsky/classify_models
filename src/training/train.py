import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    """
    Generic trainer for Faster R-CNN, SSD, EfficфientDet, DETR.
    All these models return a loss dict from forward() in train mode.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        model_name: str,
        device: torch.device,
        output_dir: str = "results",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.model_name = model_name
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = model.get_optimizer()
        self.scheduler = model.get_scheduler(self.optimizer)
        self.scaler = GradScaler("cuda", enabled=cfg["training"].get("mixed_precision", True))

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "epoch_time": [],
        }

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f"[{self.model_name}] Epoch {epoch}")

        for images, targets in pbar:
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            self.optimizer.zero_grad()

            with autocast("cuda", enabled=self.cfg["training"].get("mixed_precision", True)):
                loss_dict = self.model(images, targets)

                # Sum all losses
                if isinstance(loss_dict, dict):
                    loss = sum(v for v in loss_dict.values() if v.requires_grad or v.is_floating_point())
                else:
                    loss = loss_dict

            self.scaler.scale(loss).backward()
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate_one_epoch(self, epoch: int) -> float:
        self.model.train()  # detection models need train mode for loss
        total_loss = 0.0
        n_batches = 0

        for images, targets in tqdm(
            self.val_loader, desc=f"[{self.model_name}] Val {epoch}", leave=False
        ):
            images = images.to(self.device)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with autocast("cuda", enabled=self.cfg["training"].get("mixed_precision", True)):
                loss_dict = self.model(images, targets)
                if isinstance(loss_dict, dict):
                    loss = sum(v for v in loss_dict.values() if v.is_floating_point())
                else:
                    loss = loss_dict

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train(self, epochs: int) -> Dict:
        # Number of initial epochs to keep the backbone frozen, before unfreezing
        # and switching to a freshly-built optimizer/scheduler over all params.
        # Models that support this expose freeze_backbone()/unfreeze_backbone();
        # models that don't (e.g. DETR, which freezes via LoRA/PEFT already) are
        # left untouched.
        freeze_epochs = self.cfg["training"].get("freeze_backbone_epochs", 0)

        best_val_loss = float("inf")
        best_ckpt = self.output_dir / f"{self.model_name}_best.pt"

        for epoch in range(1, epochs + 1):
            if epoch == freeze_epochs + 1 and hasattr(self.model, "unfreeze_backbone"):
                self.model.unfreeze_backbone()
                # Rebuild optimizer/scheduler so newly-unfrozen params are included
                self.optimizer = self.model.get_optimizer()
                self.scheduler = self.model.get_scheduler(self.optimizer)
                print(f"[{self.model_name}] Backbone unfrozen at epoch {epoch}")

            t0 = time.time()

            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate_one_epoch(epoch)
            self.scheduler.step()

            elapsed = time.time() - t0
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["epoch_time"].append(elapsed)

            print(
                f"[{self.model_name}] Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"time={elapsed:.1f}s"
            )

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": val_loss,
                    },
                    best_ckpt,
                )

            # Periodic checkpoint
            if epoch % self.cfg["logging"].get("save_every", 5) == 0:
                torch.save(
                    self.model.state_dict(),
                    self.output_dir / f"{self.model_name}_epoch{epoch}.pt",
                )

        return self.history