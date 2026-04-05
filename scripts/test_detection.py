#!/usr/bin/env python3
"""
Test YOLOX-Nano ReLU INT8 con imagenes reales de COCO
Descarga imagenes, ejecuta deteccion, dibuja bounding boxes y guarda resultados.
"""

import os
import numpy as np
import torch
import requests
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO

from yolox_nano_int8_full import (
    YOLOXNanoReLU, fuse_model, decode_outputs, postprocess, COCO_CLASSES
)

# Colores por clase (generados deterministicamente)
np.random.seed(0)
COLORS = [(int(r), int(g), int(b)) for r, g, b in np.random.randint(60, 255, (80, 3))]

# Imagenes de test de COCO val2017 (URLs publicas oficiales)
TEST_IMAGES = {
    "personas_perro": "http://images.cocodataset.org/val2017/000000039769.jpg",
    "autobus": "http://images.cocodataset.org/val2017/000000087038.jpg",
    "cocina": "http://images.cocodataset.org/val2017/000000037777.jpg",
    "caballos": "http://images.cocodataset.org/val2017/000000252219.jpg",
    "comida": "http://images.cocodataset.org/val2017/000000007386.jpg",
    "trafico": "http://images.cocodataset.org/val2017/000000289343.jpg",
    "deportes": "http://images.cocodataset.org/val2017/000000017627.jpg",
    "salon": "http://images.cocodataset.org/val2017/000000080340.jpg",
}


def download_image(url, name):
    """Descarga una imagen desde URL"""
    print(f"  Descargando {name}... ", end="", flush=True)
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        print(f"OK ({img.size[0]}x{img.size[1]})")
        return img
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def preprocess(pil_img, input_size=(416, 416)):
    """Preprocesado oficial: BGR, aspect ratio, pad 114"""
    img_np = np.array(pil_img)[:, :, ::-1].copy()  # RGB -> BGR
    h, w = img_np.shape[:2]
    target_h, target_w = input_size

    ratio = min(target_h / h, target_w / w)
    new_h, new_w = int(h * ratio), int(w * ratio)

    # Resize manteniendo aspect ratio
    resized = np.array(pil_img.resize((new_w, new_h), Image.BILINEAR))[:, :, ::-1].copy()

    # Pad con 114
    padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w, :] = resized

    tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0)
    return tensor, ratio


def draw_detections(pil_img, detections, ratio):
    """Dibuja bounding boxes sobre la imagen"""
    draw = ImageDraw.Draw(pil_img)
    w, h = pil_img.size

    # Intentar cargar fuente, si no usar default
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except (IOError, OSError):
            font = ImageFont.load_default()
            font_small = font

    for det in detections:
        cls_id = det['class']
        score = det['score']
        cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"
        color = COLORS[cls_id % len(COLORS)]

        # Escalar bbox de vuelta a la imagen original
        x1 = det['bbox'][0] / ratio
        y1 = det['bbox'][1] / ratio
        x2 = det['bbox'][2] / ratio
        y2 = det['bbox'][3] / ratio

        # Clamp a limites de imagen
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        # Dibujar rectangulo (3px de grosor)
        for t in range(3):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        # Etiqueta con fondo
        label = f"{cls_name} {score:.0%}"
        bbox_label = draw.textbbox((x1, y1), label, font=font)
        lw = bbox_label[2] - bbox_label[0] + 6
        lh = bbox_label[3] - bbox_label[1] + 4
        draw.rectangle([x1, y1 - lh - 2, x1 + lw, y1], fill=color)
        draw.text((x1 + 3, y1 - lh - 1), label, fill="white", font=font)

    return pil_img


def main():
    OUT_DIR = "C:/project/vitis-ai/workspace/results/images_src"
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("  YOLOX-Nano ReLU - Test de Deteccion con Imagenes Reales")
    print("=" * 70)

    # Cargar modelo
    print("\n>>> Cargando modelo...")
    model = YOLOXNanoReLU(num_classes=80)
    ckpt = torch.load(
        "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/float/yolox_nano.pth",
        map_location="cpu", weights_only=False
    )
    model.load_state_dict(ckpt["model"], strict=True)
    fuse_model(model)
    model.eval()
    print("  Modelo cargado y fusionado OK")

    # Descargar imagenes
    print("\n>>> Descargando imagenes de COCO val2017...")
    images = {}
    for name, url in TEST_IMAGES.items():
        img = download_image(url, name)
        if img is not None:
            images[name] = img

    if not images:
        print("ERROR: No se pudo descargar ninguna imagen")
        return

    # Ejecutar deteccion en cada imagen
    print(f"\n>>> Ejecutando deteccion en {len(images)} imagenes...")
    print("=" * 70)

    conf_threshold = 0.25
    nms_threshold = 0.45

    for name, pil_img in images.items():
        print(f"\n--- {name} ({pil_img.size[0]}x{pil_img.size[1]}) ---")

        # Preprocesar
        input_tensor, ratio = preprocess(pil_img)

        # Inferencia
        with torch.no_grad():
            outputs = model(input_tensor)

        # Decodificar y postprocesar
        predictions = decode_outputs(outputs)
        detections = postprocess(predictions, conf_threshold, nms_threshold)

        # Mostrar resultados
        if len(detections) == 0:
            print(f"  Sin detecciones (conf > {conf_threshold})")
        else:
            print(f"  {len(detections)} detecciones:")
            for det in detections:
                cls_name = COCO_CLASSES[det['class']]
                print(f"    {cls_name:<20} {det['score']:.1%}  "
                      f"bbox=[{det['bbox'][0]:.0f}, {det['bbox'][1]:.0f}, "
                      f"{det['bbox'][2]:.0f}, {det['bbox'][3]:.0f}]")

        # Dibujar y guardar
        result_img = pil_img.copy()
        draw_detections(result_img, detections, ratio)
        out_path = os.path.join(OUT_DIR, f"{name}.jpg")
        result_img.save(out_path, quality=95)
        print(f"  Guardado: {out_path}")

    print("\n" + "=" * 70)
    print(f"  RESULTADOS guardados en: {OUT_DIR}")
    print(f"  Threshold de confianza: {conf_threshold}")
    print("=" * 70)


if __name__ == "__main__":
    main()
