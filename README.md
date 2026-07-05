# CV Object Detection Benchmark

Сравнение 5 моделей детекции объектов на Pascal VOC:
**YOLOv8 · Faster R-CNN · SSD · EfficientDet · DETR (с LoRA)**

## Быстрый старт

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Скачать Pascal VOC 2012
python -c "
import torchvision
torchvision.datasets.VOCDetection('data/raw', year='2012', download=True)
"

# 3. Обучить все модели
python main.py --model all

# 4. Только одну модель
python main.py --model yolov8
python main.py --model detr      # DETR с LoRA
python main.py --model faster_rcnn --epochs 10
```

## Структура

```
cv-project/
├── configs/
│   └── default.yaml          # все гиперпараметры
├── data/
│   ├── raw/                  # Pascal VOC
│   └── processed/
├── src/
│   ├── dataset/dataset.py    # VOCDataset + аугментации
│   ├── models/
│   │   ├── yolo.py           # YOLOv8 (ultralytics)
│   │   ├── faster_rcnn.py    # Faster R-CNN (torchvision)
│   │   ├── ssd.py            # SSD300 (torchvision)
│   │   ├── efficientdet.py   # EfficientDet-D0 (effdet)
│   │   └── detr.py           # DETR + LoRA (transformers + peft)
│   ├── training/train.py     # единый Trainer
│   ├── evaluation/metrics.py # mAP, precision, recall, F1
│   └── utils/utils.py        # графики, визуализация
├── results/
│   ├── plots/                # графики обучения и сравнений
│   └── logs/                 # чекпоинты
├── main.py
└── requirements.txt
```

## Модели

| Модель       | Тип        | Backbone     | Особенность            |
|--------------|------------|--------------|------------------------|
| YOLOv8n      | one-stage  | CSPDarknet   | ultralytics pipeline   |
| Faster R-CNN | two-stage  | MobileNetV3-Large-FPN | RPN + RoI Align        |
| SSD300       | one-stage  | VGG16        | multi-scale anchors    |
| EfficientDet | one-stage  | EfficientNet | BiFPN neck             |
| DETR         | transformer| ResNet50     | LoRA на attention слоях|

## Метрики

- **mAP@0.5** — mean Average Precision при IoU=0.5
- **Precision** — точность детекций
- **Recall** — полнота детекций
- **F1** — гармоническое среднее P и R

## Результаты

После обучения в `results/plots/`:
- `training_curves.png` — loss по эпохам
- `metrics_comparison.png` — сравнение метрик
- `per_class_ap.png` — AP по классам (heatmap)
- `metrics_table.csv` — итоговая таблица

## LoRA для DETR

DETR сходится медленно (~300 эпох полного обучения). LoRA замораживает backbone и большую часть трансформера, обучая только низкоранговые адаптеры в attention слоях — это ускоряет fine-tuning в 3-5x при минимальной потере качества.

Настройки в `configs/default.yaml`:
```yaml
detr:
  use_lora: true
  lora_r: 8
  lora_alpha: 16
  lora_target_modules: ["q_proj", "v_proj", "k_proj", "out_proj"]
```