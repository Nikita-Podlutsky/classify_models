import time
import torch
import json
from pathlib import Path
import numpy as np
from main import build_model, load_config
from src.dataset.dataset import get_dataloaders

@torch.no_grad()
def benchmark_model(model_name: str, cfg: dict, test_loader, device: torch.device):
    num_classes = cfg["dataset"]["num_classes"]
    model = build_model(model_name, cfg, num_classes).to(device)
    model.eval()

    # 1. Считаем параметры
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Пытаемся загрузить обученные веса для реалистичного теста
    ckpt_path = Path(cfg["logging"]["log_dir"]) / f"{model_name}_best.pt"
    if model_name == "yolo26":
        from src.models.yolo import find_yolo_checkpoint
        best_ckpt = find_yolo_checkpoint("results/logs")
        if best_ckpt is not None:
            model.load(str(best_ckpt))
            print(f"[{model_name}] loaded weights for benchmarking.")
        else:
            print(f"[{model_name}] no trained checkpoint found, benchmarking pretrained weights.")
    elif ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)
        print(f"[{model_name}] loaded weights for benchmarking.")

    # Получаем один батч для замера скорости
    images, _ = next(iter(test_loader))
    images = images.to(device)

    # YOLO26Model оборачивает ultralytics.YOLO и не реализует torch forward()
    # напрямую (у него нет nn.Module.forward, только .predict()/.model).
    # Для честного сравнения "сырой" скорости сети берём внутренний
    # nn.Module (model.model.model), а не .predict(), который включает
    # накладные расходы на препроцессинг/постпроцессинг ultralytics.
    if model_name == "yolo26":
        forward_fn = lambda x: model.model.model(x)
    else:
        forward_fn = lambda x: model(x)

    # Разогрев GPU (Warm-up)
    for _ in range(10):
        _ = forward_fn(images)

    # Измерение задержки (Latency)
    times = []
    if device.type == "cuda":
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(50):
            starter.record()
            _ = forward_fn(images)
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            times.append(curr_time)
    else:
        for _ in range(50):
            t0 = time.time()
            _ = forward_fn(images)
            times.append((time.time() - t0) * 1000)

    mean_latency = np.mean(times) / images.shape[0] # на одну картинку в мс
    fps = 1000.0 / mean_latency

    return {
        "total_params_M": round(total_params / 1e6, 2),
        "trainable_params_M": round(trainable_params / 1e6, 2),
        "latency_ms": round(mean_latency, 2),
        "fps": round(fps, 1)
    }

def main():
    cfg = load_config("configs/default.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(cfg)
    
    models = ["yolo26", "faster_rcnn", "ssd", "efficientdet", "detr"]
    results = {}
    
    for m in models:
        try:
            print(f"Benchmarking {m}...")
            results[m] = benchmark_model(m, cfg, test_loader, device)
        except Exception as e:
            print(f"Error benchmarking {m}: {e}")
            
    # Сохраняем дополнительные метрики
    with open("results/speed_metrics.json", "w") as f:
        json.dump(results, f, indent=4)
    print("Benchmarking finished. Results saved to results/speed_metrics.json")

if __name__ == "__main__":
    main()