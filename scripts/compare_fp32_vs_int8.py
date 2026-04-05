#!/usr/bin/env python3
"""
Comparacion FP32 vs INT8 (cuantizado) del YOLOX-Nano ReLU
Ambos modelos usan ReLU. La diferencia es la precision numerica.
"""

import os
import numpy as np
import torch
import onnxruntime as ort
import requests
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO

from yolox_nano_int8_full import (
    YOLOXNanoReLU, fuse_model, decode_outputs, postprocess, COCO_CLASSES
)

np.random.seed(0)
COLORS = [(int(r), int(g), int(b)) for r, g, b in np.random.randint(60, 255, (80, 3))]

TEST_IMAGES = {
    "gatos": "http://images.cocodataset.org/val2017/000000039769.jpg",
    "calle": "http://images.cocodataset.org/val2017/000000087038.jpg",
    "cocina": "http://images.cocodataset.org/val2017/000000037777.jpg",
    "caballos": "http://images.cocodataset.org/val2017/000000252219.jpg",
    "moto": "http://images.cocodataset.org/val2017/000000007386.jpg",
    "trafico": "http://images.cocodataset.org/val2017/000000289343.jpg",
    "coches": "http://images.cocodataset.org/val2017/000000017627.jpg",
    "personas": "http://images.cocodataset.org/val2017/000000080340.jpg",
}


def download_image(url, name):
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        print(f"  ERROR descargando {name}: {e}")
        return None


def preprocess(pil_img, input_size=(416, 416)):
    img_np = np.array(pil_img)[:, :, ::-1].copy()  # RGB->BGR
    h, w = img_np.shape[:2]
    ratio = min(input_size[0] / h, input_size[1] / w)
    new_h, new_w = int(h * ratio), int(w * ratio)
    resized = np.array(pil_img.resize((new_w, new_h), Image.BILINEAR))[:, :, ::-1].copy()
    padded = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w, :] = resized
    tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0)
    return tensor, ratio


def draw_boxes(pil_img, detections, ratio, title="", color_offset=0):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()

    for det in detections:
        cls_id = det['class']
        score = det['score']
        cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"
        color = COLORS[cls_id % len(COLORS)]

        x1 = max(0, min(det['bbox'][0] / ratio, w))
        y1 = max(0, min(det['bbox'][1] / ratio, h))
        x2 = max(0, min(det['bbox'][2] / ratio, w))
        y2 = max(0, min(det['bbox'][3] / ratio, h))

        for t in range(3):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        label = f"{cls_name} {score:.0%}"
        bb = draw.textbbox((x1, y1), label, font=font)
        lw, lh = bb[2] - bb[0] + 6, bb[3] - bb[1] + 4
        draw.rectangle([x1, y1 - lh - 2, x1 + lw, y1], fill=color)
        draw.text((x1 + 3, y1 - lh - 1), label, fill="white", font=font)

    # Titulo en la esquina superior
    if title:
        try:
            title_font = ImageFont.truetype("arial.ttf", 18)
        except (IOError, OSError):
            title_font = font
        bb = draw.textbbox((0, 0), title, font=title_font)
        tw, th = bb[2] - bb[0] + 10, bb[3] - bb[1] + 8
        draw.rectangle([0, 0, tw, th], fill="black")
        draw.text((5, 2), title, fill="white", font=title_font)

    return img


def decode_onnx_outputs(onnx_outputs, strides=[8, 16, 32], num_classes=80):
    """Decodifica salidas ONNX (misma logica que para PyTorch)"""
    all_boxes = []
    for i, (out_np, stride) in enumerate(zip(onnx_outputs, strides)):
        out = torch.from_numpy(out_np)
        b, c, h, w = out.shape
        out = out.reshape(b, c, h * w).permute(0, 2, 1)

        yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        grid = torch.stack([xv, yv], dim=-1).reshape(1, h * w, 2).float()

        xy = (out[:, :, :2] + grid) * stride
        wh = torch.exp(out[:, :, 2:4]) * stride
        obj = torch.sigmoid(out[:, :, 4:5])
        cls = torch.sigmoid(out[:, :, 5:])

        boxes = torch.cat([xy, wh, obj, cls], dim=-1)
        all_boxes.append(boxes)
    return torch.cat(all_boxes, dim=1)


def main():
    OUT_DIR = "C:/project/vitis-ai/workspace/results/comparisons/fp32_vs_int8"
    os.makedirs(OUT_DIR, exist_ok=True)
    ONNX_PATH = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/quantized/yolox_nano_onnx_pt.onnx"
    FLOAT_PTH = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/float/yolox_nano.pth"

    CONF_THRESH = 0.25
    NMS_THRESH = 0.45

    print("=" * 80)
    print("  COMPARACION: FP32 (float) vs INT8 (cuantizado)")
    print("  Ambos modelos: YOLOX-Nano con ReLU, entrenado en COCO2017")
    print("=" * 80)

    # --- Cargar modelo FP32 ---
    print("\n>>> Cargando modelo FP32 (float)...")
    model_fp32 = YOLOXNanoReLU(num_classes=80)
    ckpt = torch.load(FLOAT_PTH, map_location="cpu", weights_only=False)
    model_fp32.load_state_dict(ckpt["model"], strict=True)
    fuse_model(model_fp32)
    model_fp32.eval()
    print("  FP32 OK")

    # --- Cargar modelo INT8 (ONNX cuantizado) ---
    print(">>> Cargando modelo INT8 (ONNX cuantizado)...")
    sess_int8 = ort.InferenceSession(ONNX_PATH)
    input_name = sess_int8.get_inputs()[0].name
    print("  INT8 OK")

    # --- Descargar imagenes ---
    print("\n>>> Descargando imagenes...")
    images = {}
    for name, url in TEST_IMAGES.items():
        img = download_image(url, name)
        if img is not None:
            images[name] = img
            print(f"  {name}: {img.size[0]}x{img.size[1]}")

    # --- Procesar cada imagen ---
    print("\n" + "=" * 80)
    print(f"  {'Imagen':<12} | {'FP32 dets':>10} | {'INT8 dets':>10} | Diferencias")
    print("-" * 80)

    summary = []

    for name, pil_img in images.items():
        input_tensor, ratio = preprocess(pil_img)
        input_np = input_tensor.numpy()

        # --- FP32 ---
        with torch.no_grad():
            fp32_outs = model_fp32(input_tensor)
        fp32_preds = decode_outputs(fp32_outs)
        fp32_dets = postprocess(fp32_preds, CONF_THRESH, NMS_THRESH)

        # --- INT8 (ONNX) ---
        int8_outs = sess_int8.run(None, {input_name: input_np})
        int8_preds = decode_onnx_outputs(int8_outs)
        int8_dets = postprocess(int8_preds, CONF_THRESH, NMS_THRESH)

        # --- Analisis de diferencias ---
        fp32_classes = set((d['class'], COCO_CLASSES[d['class']]) for d in fp32_dets)
        int8_classes = set((d['class'], COCO_CLASSES[d['class']]) for d in int8_dets)

        only_fp32 = fp32_classes - int8_classes
        only_int8 = int8_classes - fp32_classes
        common = fp32_classes & int8_classes

        diff_str = ""
        if only_fp32:
            diff_str += f"Solo FP32: {', '.join(c[1] for c in only_fp32)}  "
        if only_int8:
            diff_str += f"Solo INT8: {', '.join(c[1] for c in only_int8)}  "
        if not only_fp32 and not only_int8:
            diff_str = "Mismas clases detectadas"

        print(f"  {name:<12} | {len(fp32_dets):>10} | {len(int8_dets):>10} | {diff_str}")

        summary.append({
            'name': name,
            'fp32_count': len(fp32_dets),
            'int8_count': len(int8_dets),
            'fp32_dets': fp32_dets,
            'int8_dets': int8_dets,
        })

        # --- Dibujar imagenes lado a lado ---
        img_fp32 = draw_boxes(pil_img, fp32_dets, ratio, title="FP32 (float32)")
        img_int8 = draw_boxes(pil_img, int8_dets, ratio, title="INT8 (cuantizado)")

        # Combinar lado a lado
        w, h = pil_img.size
        combined = Image.new("RGB", (w * 2 + 10, h), color=(40, 40, 40))
        combined.paste(img_fp32, (0, 0))
        combined.paste(img_int8, (w + 10, 0))

        out_path = os.path.join(OUT_DIR, f"{name}_fp32_vs_int8.jpg")
        combined.save(out_path, quality=95)

        # Guardar tambien individuales
        img_fp32.save(os.path.join(OUT_DIR, f"{name}_fp32.jpg"), quality=95)
        img_int8.save(os.path.join(OUT_DIR, f"{name}_int8.jpg"), quality=95)

    # --- Resumen detallado ---
    print("\n" + "=" * 80)
    print("  DETALLE POR IMAGEN")
    print("=" * 80)

    total_fp32 = 0
    total_int8 = 0

    for s in summary:
        name = s['name']
        print(f"\n--- {name} ---")

        # FP32
        print(f"  FP32 ({s['fp32_count']} detecciones):")
        for d in s['fp32_dets']:
            cn = COCO_CLASSES[d['class']]
            print(f"    {cn:<18} {d['score']:.1%}")
        total_fp32 += s['fp32_count']

        # INT8
        print(f"  INT8 ({s['int8_count']} detecciones):")
        for d in s['int8_dets']:
            cn = COCO_CLASSES[d['class']]
            print(f"    {cn:<18} {d['score']:.1%}")
        total_int8 += s['int8_count']

        # Comparar scores de clases comunes
        fp32_by_cls = {}
        for d in s['fp32_dets']:
            cn = COCO_CLASSES[d['class']]
            if cn not in fp32_by_cls or d['score'] > fp32_by_cls[cn]:
                fp32_by_cls[cn] = d['score']

        int8_by_cls = {}
        for d in s['int8_dets']:
            cn = COCO_CLASSES[d['class']]
            if cn not in int8_by_cls or d['score'] > int8_by_cls[cn]:
                int8_by_cls[cn] = d['score']

        all_cls = set(fp32_by_cls.keys()) | set(int8_by_cls.keys())
        if all_cls:
            print(f"  {'Clase':<18} {'FP32':>8} {'INT8':>8} {'Diff':>8}")
            print(f"  {'-'*44}")
            for cls in sorted(all_cls):
                f = fp32_by_cls.get(cls, 0)
                i = int8_by_cls.get(cls, 0)
                diff = i - f
                marker = ""
                if f == 0:
                    marker = " <-- solo INT8"
                elif i == 0:
                    marker = " <-- solo FP32"
                elif abs(diff) > 0.15:
                    marker = " <-- gran diferencia"
                print(f"  {cls:<18} {f:>7.1%} {i:>7.1%} {diff:>+7.1%}{marker}")

    # --- Resumen final ---
    print("\n" + "=" * 80)
    print("  RESUMEN GLOBAL")
    print("=" * 80)
    print(f"""
  Total detecciones FP32:  {total_fp32}
  Total detecciones INT8:  {total_int8}
  Diferencia:              {total_int8 - total_fp32:+d} ({(total_int8/max(total_fp32,1)-1)*100:+.1f}%)

  Recordatorio de mAP oficial (COCO val2017):
    FP32:                  0.220 mAP
    INT8 (PTQ directo):    0.136 mAP  (-38% perdida)
    INT8 (QAT):            0.210 mAP  (-4.5% perdida)

  El ONNX cuantizado usa PTQ (post-training quantization).
  La version QAT tiene mejor accuracy pero requiere el .xmodel.

  Imagenes guardadas en: {OUT_DIR}
""")


if __name__ == "__main__":
    main()
