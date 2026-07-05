import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

# Список классов VOC
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", 
    "bus", "car", "cat", "chair", "cow", 
    "diningtable", "dog", "horse", "motorbike", "person", 
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
class_to_idx = {name: i for i, name in enumerate(VOC_CLASSES)}

def convert_box(size, box):
    """Конвертация координат [xmin, ymin, xmax, ymax] в нормированные [x, y, w, h]"""
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x_center = (box[0] + box[2]) / 2.0 * dw
    y_center = (box[1] + box[3]) / 2.0 * dh
    w = (box[2] - box[0]) * dw
    h = (box[3] - box[1]) * dh
    return (x_center, y_center, w, h)

def process_split(split_name, image_ids, voc_dir, target_dir):
    """Копирует изображения и конвертирует XML в YOLO .txt"""
    print(f"Обработка выборки: {split_name} ({len(image_ids)} изображений)...")
    
    images_target_dir = target_dir / "images" / split_name
    labels_target_dir = target_dir / "labels" / split_name
    
    images_target_dir.mkdir(parents=True, exist_ok=True)
    labels_target_dir.mkdir(parents=True, exist_ok=True)
    
    for img_id in tqdm(image_ids):
        # Определение путей
        src_img = voc_dir / "JPEGImages" / f"{img_id}.jpg"
        src_xml = voc_dir / "Annotations" / f"{img_id}.xml"
        
        dst_img = images_target_dir / f"{img_id}.jpg"
        dst_txt = labels_target_dir / f"{img_id}.txt"
        
        if not src_img.exists() or not src_xml.exists():
            continue
            
        # 1. Копируем изображение
        shutil.copy(src_img, dst_img)
        
        # 2. Парсим XML и конвертируем в YOLO-формат
        tree = ET.parse(src_xml)
        root = tree.getroot()
        
        size_elem = root.find("size")
        width = int(size_elem.find("width").text)
        height = int(size_elem.find("height").text)
        
        if width == 0 or height == 0:
            continue
            
        yolo_lines = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text
            if cls_name not in class_to_idx:
                continue
            cls_id = class_to_idx[cls_name]
            
            xml_box = obj.find("bndbox")
            xmin = float(xml_box.find("xmin").text)
            ymin = float(xml_box.find("ymin").text)
            xmax = float(xml_box.find("xmax").text)
            ymax = float(xml_box.find("ymax").text)
            
            x, y, w, h = convert_box((width, height), (xmin, ymin, xmax, ymax))
            yolo_lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            
        # Записываем файл .txt, если в нём есть размеченные объекты
        if yolo_lines:
            with open(dst_txt, "w") as f:
                f.write("\n".join(yolo_lines))

def main():
    # Путь к исходному VOC2012 на основе вашей структуры
    voc_dir = Path("data/raw/VOCdevkit/VOC2012")
    # Путь, куда мы сохраним подготовленный YOLO датасет
    target_dir = Path("data/yolo")
    
    # Чтение файлов разбиения
    train_txt = voc_dir / "ImageSets" / "Main" / "train.txt"
    val_txt = voc_dir / "ImageSets" / "Main" / "val.txt"
    
    if not train_txt.exists() or not val_txt.exists():
        print(f"Ошибка: не найдены файлы сплитов в {voc_dir / 'ImageSets/Main'}")
        return
        
    with open(train_txt, "r") as f:
        train_ids = [line.strip() for line in f if line.strip()]
        
    with open(val_txt, "r") as f:
        val_ids = [line.strip() for line in f if line.strip()]
        
    process_split("train", train_ids, voc_dir, target_dir)
    process_split("val", val_ids, voc_dir, target_dir)
    print("\nПодготовка датасета завершена успешно!")

if __name__ == "__main__":
    main()