"""
main.py — точка входа в проект.

Примеры запуска:
  python main.py --model all              # обучить все модели
  python main.py --model yolo26           # только YOLO26
  python main.py --model detr             # только DETR (с LoRA)
  python main.py --eval_only              # только оценка по сохранённым чекпоинтам
  python main.py --model faster_rcnn --epochs 10
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.dataset.dataset import get_dataloaders, VOC_CLASSES
from src.evaluation.metrics import run_evaluation
from src.training.train import Trainer
from src.utils.utils import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_per_class_ap,
    plot_training_curves,
    save_metrics_table,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(model_name: str, cfg: dict, num_classes: int):
    if model_name == "yolo26":
        from src.models.yolo import YOLO26Model
        return YOLO26Model(cfg["models"]["yolo26"], num_classes, VOC_CLASSES)

    elif model_name == "faster_rcnn":
        from src.models.faster_rcnn import FasterRCNNModel
        return FasterRCNNModel(cfg["models"]["faster_rcnn"], num_classes)

    elif model_name == "ssd":
        from src.models.ssd import SSDModel
        return SSDModel(cfg["models"]["ssd"], num_classes)

    elif model_name == "efficientdet":
        from src.models.efficientdet import EfficientDetModel
        return EfficientDetModel(cfg["models"]["efficientdet"], num_classes)

    elif model_name == "detr":
        from src.models.detr import DETRModel
        return DETRModel(cfg["models"]["detr"], num_classes)

    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_model(model_name: str, cfg: dict, device: torch.device, args):
    print(f"\n{'='*60}")
    print(f"  Model: {model_name.upper()}")
    print(f"{'='*60}")

    num_classes = cfg["dataset"]["num_classes"]
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    # YOLO26 has its own training/evaluation loop via ultralytics
    if model_name == "yolo26":
        from src.models.yolo import YOLO26Model
        model = YOLO26Model(cfg["models"]["yolo26"], num_classes, VOC_CLASSES)
        history = {"train_loss": [], "val_loss": [], "epoch_time": []}

        # Build dataset.yaml for ultralytics
        yolo_yaml = {
            "path": str(Path("data/yolo").resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": num_classes,
            "names": VOC_CLASSES,
        }
        yaml_path = "configs/yolo_dataset.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(yolo_yaml, f)

        if args.eval_only:
            print(f"[{model_name}] Running evaluation only...")
            from src.models.yolo import find_yolo_checkpoint
            best_ckpt = find_yolo_checkpoint("results/logs")
            if best_ckpt is not None:
                print(f"Loading trained weights from {best_ckpt}...")
                model.load(str(best_ckpt))
            else:
                print("Warning: no yolo26 best.pt found anywhere. Evaluating pretrained-only weights!")
            metrics = model.evaluate(yaml_path)
            return history, metrics

        model.train_model(
            data_yaml=yaml_path,
            output_dir="results/logs",
            device=str(device).replace("cuda:", "") if "cuda" in str(device) else "cpu",
        )
        metrics = model.evaluate(yaml_path)
        return history, metrics

    # Generic builder for other models
    model = build_model(model_name, cfg, num_classes).to(device)
    epochs = args.epochs or cfg["models"][model_name]["epochs"]

    # --- Обработка режима ОЦЕНКИ ОБУЧЕННОЙ МОДЕЛИ ---
    if args.eval_only:
        print(f"[{model_name}] Eval-only mode. Loading best checkpoint...")
        history = {"train_loss": [], "val_loss": [], "epoch_time": []}
        ckpt_path = Path(cfg["logging"]["log_dir"]) / f"{model_name}_best.pt"
        
        if ckpt_path.exists():
            print(f"Loading weights from {ckpt_path}...")
            checkpoint = torch.load(ckpt_path, map_location=device)
            
            # Извлекаем веса (поддерживает как сырой state_dict, так и упакованный в словарь)
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
            
            try:
                model.load_state_dict(state_dict)
                print("Weights loaded successfully.")
            except Exception as e:
                print(f"Strict loading failed: {e}. Retrying with strict=False...")
                model.load_state_dict(state_dict, strict=False)
        else:
            print(f"Warning: Checkpoint {ckpt_path} not found. Running evaluation on randomly initialized weights!")
    
    # --- Обычный режим ОБУЧЕНИЯ ---
    else:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            model_name=model_name,
            device=device,
            output_dir=cfg["logging"]["log_dir"],
        )
        history = trainer.train(epochs=epochs)

    # Evaluate on test set
    print(f"\nEvaluating {model_name} on test set...")
    model.eval()
    metrics = run_evaluation(model, test_loader, num_classes, device, score_threshold = 0.5)
    print(f"  mAP@0.5:   {metrics['mAP50']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")

    return history, metrics


def main():
    parser = argparse.ArgumentParser(description="CV Object Detection Benchmark")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "yolo26", "faster_rcnn", "ssd", "efficientdet", "detr"],
        help="Which model(s) to train",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])

    # Device
    if args.device:
        device = torch.device(args.device)
    elif cfg["training"]["device"] == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    all_models = ["yolo26", "faster_rcnn", "ssd", "efficientdet", "detr"]
    models_to_run = all_models if args.model == "all" else [args.model]

    all_histories = {}
    all_metrics = {}

    results_path = Path("results/metrics.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    for model_name in models_to_run:
        try:
            history, metrics = train_model(model_name, cfg, device, args)
            all_histories[model_name] = history
            all_metrics[model_name] = metrics
        except Exception as e:
            print(f"ERROR training/evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save metrics JSON
    with open(results_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Plots (строятся только если были запущены эпохи обучения)
    if all_histories and any(len(h["train_loss"]) > 0 for h in all_histories.values()):
        plot_training_curves(all_histories, cfg["logging"]["plot_dir"])

    if all_metrics:
        plot_metrics_comparison(all_metrics, cfg["logging"]["plot_dir"])
        plot_per_class_ap(all_metrics, VOC_CLASSES, cfg["logging"]["plot_dir"])
        save_metrics_table(all_metrics, cfg["logging"]["plot_dir"])

        # YOLO26 goes through ultralytics' own evaluate(), which doesn't
        # populate "confusion_matrix" (see src/models/yolo.py). Every other
        # model runs through run_evaluation(), which does.
        for model_name, m in all_metrics.items():
            if "confusion_matrix" in m:
                plot_confusion_matrix(
                    m["confusion_matrix"], VOC_CLASSES, model_name, cfg["logging"]["plot_dir"]
                )

    print("\nDone. Results saved to results/")


if __name__ == "__main__":
    main()