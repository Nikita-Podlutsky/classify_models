from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from ultralytics import YOLO


def find_yolo_checkpoint(output_dir: str, name: str = "yolo26") -> Optional[Path]:
    """
    Locate the best.pt produced by an ultralytics training run.

    Ultralytics does NOT treat `project=<output_dir>` as a path relative to
    cwd — it nests it under its own default runs directory, so the actual
    save location ends up as e.g. runs/detect/<output_dir>/<name>/weights/best.pt
    rather than the naive <output_dir>/<name>/weights/best.pt. Instead of
    hardcoding that (and breaking again on the next ultralytics version),
    check the known candidate locations and fall back to a recursive search,
    picking the most recently modified match if several exist.
    """
    candidates = [
        Path("runs") / "detect" / output_dir / name / "weights" / "best.pt",
        Path(output_dir) / name / "weights" / "best.pt",
        Path("runs") / "detect" / name / "weights" / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            return c

    matches = sorted(
        Path(".").rglob(f"{name}/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


class YOLO26Model(nn.Module):
    """
    YOLO26 wrapper for unified training interface.
    Ultralytics handles its own training loop internally,
    so this class provides adapt methods for our pipeline.
    """

    def __init__(self, cfg: dict, num_classes: int, class_names: List[str]):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.class_names = class_names
        variant = cfg.get("variant", "yolo26n")
        # Load pretrained (COCO) weights to start from, not a not-yet-existing
        # checkpoint. After train_model() runs, self.load() can be called with
        # the path to the resulting best.pt if further evaluation is needed.
        self.model = YOLO(f"{variant}.pt")

    def train_model(
        self,
        data_yaml: str,
        output_dir: str,
        device: str = "0",
    ) -> dict:
        """
        Run ultralytics training loop.
        Returns metrics dict.
        """
        results = self.model.train(
            data=data_yaml,
            epochs=self.cfg["epochs"],
            imgsz=640,
            batch=8,
            lr0=self.cfg["lr"],
            momentum=self.cfg["momentum"],
            weight_decay=self.cfg["weight_decay"],
            freeze=self.cfg.get("freeze_layers", None),  # e.g. 10 freezes backbone layers
            device=device,
            project=output_dir,
            name="yolo26",
            exist_ok=True,
            verbose=False,
            workers=2,
        )

        # Explicitly (re)load the best checkpoint so evaluate()/predict()
        # afterwards use the best-val weights, not just whatever was in
        # memory at the end of the last epoch.
        best_ckpt = find_yolo_checkpoint(output_dir)
        if best_ckpt is not None:
            print(f"[yolo26] loading best checkpoint: {best_ckpt}")
            self.load(str(best_ckpt))
            self._copy_ultralytics_plots(best_ckpt.parent.parent)
        else:
            print("[yolo26] warning: could not locate best.pt after training")

        return results

    def _copy_ultralytics_plots(self, run_dir: Path, dest_dir: str = "results/plots"):
        """
        Ultralytics already generates confusion_matrix.png,
        confusion_matrix_normalized.png, results.png, BoxPR_curve.png etc.
        in its own run directory. Copy the useful ones alongside our other
        models' plots instead of recomputing them.
        """
        import shutil

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        wanted = [
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "results.png",
            "BoxPR_curve.png",
            "BoxF1_curve.png",
        ]
        for fname in wanted:
            src = run_dir / fname
            if src.exists():
                shutil.copy(src, dest / f"yolo26_{fname}")
                print(f"[yolo26] copied {fname} -> {dest / f'yolo26_{fname}'}")

    def evaluate(self, data_yaml: str, device: str = "0") -> dict:
        """Run validation and return metrics."""
        metrics = self.model.val(data=data_yaml, device=device, verbose=False)
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        return {
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def predict(self, image_path: str, conf: float = 0.25) -> list:
        return self.model(image_path, conf=conf)

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        self.model = YOLO(path)