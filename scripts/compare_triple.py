#!/usr/bin/env python3
"""
Comparacion triple: FP32 vs INT8-PTQ vs INT8-QAT
- FP32: modelo float original (yolox_nano.pth)
- INT8-PTQ: ONNX cuantizado post-training (yolox_nano_onnx_pt.onnx)
- INT8-QAT: pesos entrenados con quantization-aware training (deployable.pth)
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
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
    img_np = np.array(pil_img)[:, :, ::-1].copy()
    h, w = img_np.shape[:2]
    ratio = min(input_size[0] / h, input_size[1] / w)
    new_h, new_w = int(h * ratio), int(w * ratio)
    resized = np.array(pil_img.resize((new_w, new_h), Image.BILINEAR))[:, :, ::-1].copy()
    padded = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w, :] = resized
    tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0)
    return tensor, ratio


def draw_boxes(pil_img, detections, ratio, title=""):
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


def apply_int8_quantization(model, quant_info):
    """Aplica cuantizacion INT8 simulada a los pesos del modelo usando las escalas QAT."""
    params = quant_info.get('param', {})

    quantized_count = 0
    for name, param in model.named_parameters():
        # Buscar la escala correspondiente en quant_info
        # Las keys son como "YOLOX::backbone.C3_n3.conv1.conv.weight"
        qkey = f"YOLOX::{name}"
        if qkey in params:
            bitwidth, fix_point = params[qkey][0]
            scale = 2.0 ** (-fix_point)
            # Cuantizar: round(val/scale) * scale
            qmin = -(2 ** (bitwidth - 1))
            qmax = 2 ** (bitwidth - 1) - 1
            with torch.no_grad():
                quantized = torch.clamp(torch.round(param.data / scale), qmin, qmax) * scale
                param.data.copy_(quantized)
            quantized_count += 1

    return quantized_count


def main():
    OUT_DIR = "C:/project/vitis-ai/workspace/results/comparisons/triple"
    os.makedirs(OUT_DIR, exist_ok=True)

    FLOAT_PTH = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/float/yolox_nano.pth"
    ONNX_PATH = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/quantized/yolox_nano_onnx_pt.onnx"
    QAT_PTH = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/qat/convert_qat_results/deployable.pth"
    QAT_QUANT_INFO = "C:/project/vitis-ai/workspace/models/zoo/pt_yolox-nano_3.5/pt_yolox-nano_3.5/qat/convert_qat_results/quant_info.json"

    CONF_THRESH = 0.25
    NMS_THRESH = 0.45

    print("=" * 90)
    print("  COMPARACION TRIPLE: FP32 vs INT8-PTQ vs INT8-QAT")
    print("  YOLOX-Nano ReLU, COCO2017")
    print("=" * 90)

    # --- 1. Cargar FP32 ---
    print("\n>>> [1/3] Cargando FP32 (float original)...")
    model_fp32 = YOLOXNanoReLU(num_classes=80)
    ckpt = torch.load(FLOAT_PTH, map_location="cpu", weights_only=False)
    model_fp32.load_state_dict(ckpt["model"], strict=True)
    fuse_model(model_fp32)
    model_fp32.eval()
    print("  FP32 OK")

    # --- 2. Cargar INT8-PTQ (ONNX) ---
    print(">>> [2/3] Cargando INT8-PTQ (ONNX cuantizado post-training)...")
    sess_ptq = ort.InferenceSession(ONNX_PATH)
    input_name = sess_ptq.get_inputs()[0].name
    print("  INT8-PTQ OK")

    # --- 3. Cargar INT8-QAT ---
    print(">>> [3/3] Cargando INT8-QAT (quantization-aware training)...")
    model_qat = YOLOXNanoReLU(num_classes=80)
    qat_state = torch.load(QAT_PTH, map_location="cpu", weights_only=False)
    model_qat.load_state_dict(qat_state, strict=True)
    fuse_model(model_qat)

    # Aplicar cuantizacion INT8 con las escalas del QAT
    with open(QAT_QUANT_INFO) as f:
        qat_quant_info = json.load(f)
    n_quantized = apply_int8_quantization(model_qat, qat_quant_info)
    model_qat.eval()
    print(f"  INT8-QAT OK ({n_quantized} tensores cuantizados con escalas QAT)")

    # --- Descargar imagenes ---
    print("\n>>> Descargando imagenes...")
    images = {}
    for name, url in TEST_IMAGES.items():
        img = download_image(url, name)
        if img is not None:
            images[name] = img
            print(f"  {name}: {img.size[0]}x{img.size[1]}")

    # --- Procesar cada imagen ---
    print("\n" + "=" * 90)
    print(f"  {'Imagen':<12} | {'FP32':>6} | {'PTQ':>6} | {'QAT':>6} | Notas")
    print("-" * 90)

    summary = []

    for name, pil_img in images.items():
        input_tensor, ratio = preprocess(pil_img)
        input_np = input_tensor.numpy()

        # --- FP32 ---
        with torch.no_grad():
            fp32_outs = model_fp32(input_tensor)
        fp32_preds = decode_outputs(fp32_outs)
        fp32_dets = postprocess(fp32_preds, CONF_THRESH, NMS_THRESH)

        # --- INT8-PTQ (ONNX) ---
        ptq_outs = sess_ptq.run(None, {input_name: input_np})
        ptq_preds = decode_onnx_outputs(ptq_outs)
        ptq_dets = postprocess(ptq_preds, CONF_THRESH, NMS_THRESH)

        # --- INT8-QAT ---
        with torch.no_grad():
            qat_outs = model_qat(input_tensor)
        qat_preds = decode_outputs(qat_outs)
        qat_dets = postprocess(qat_preds, CONF_THRESH, NMS_THRESH)

        # --- Notas ---
        fp32_cls = set(COCO_CLASSES[d['class']] for d in fp32_dets)
        ptq_cls = set(COCO_CLASSES[d['class']] for d in ptq_dets)
        qat_cls = set(COCO_CLASSES[d['class']] for d in qat_dets)

        notes = ""
        if qat_cls == fp32_cls:
            notes = "QAT = FP32 clases"
        elif len(qat_cls & fp32_cls) > len(ptq_cls & fp32_cls):
            notes = "QAT mas cercano a FP32"
        elif len(qat_cls & fp32_cls) == len(ptq_cls & fp32_cls):
            notes = "QAT ~ PTQ"

        lost_ptq = fp32_cls - ptq_cls
        lost_qat = fp32_cls - qat_cls
        if lost_ptq and not lost_qat:
            notes += f" | PTQ pierde: {', '.join(sorted(lost_ptq))}"

        print(f"  {name:<12} | {len(fp32_dets):>6} | {len(ptq_dets):>6} | {len(qat_dets):>6} | {notes}")

        summary.append({
            'name': name,
            'fp32_dets': fp32_dets,
            'ptq_dets': ptq_dets,
            'qat_dets': qat_dets,
        })

        # --- Generar imagen triple ---
        img_fp32 = draw_boxes(pil_img, fp32_dets, ratio, title=f"FP32 ({len(fp32_dets)} dets)")
        img_ptq = draw_boxes(pil_img, ptq_dets, ratio, title=f"INT8-PTQ ({len(ptq_dets)} dets)")
        img_qat = draw_boxes(pil_img, qat_dets, ratio, title=f"INT8-QAT ({len(qat_dets)} dets)")

        w, h = pil_img.size
        gap = 6
        combined = Image.new("RGB", (w * 3 + gap * 2, h), color=(40, 40, 40))
        combined.paste(img_fp32, (0, 0))
        combined.paste(img_ptq, (w + gap, 0))
        combined.paste(img_qat, (w * 2 + gap * 2, 0))

        combined.save(os.path.join(OUT_DIR, f"{name}_triple.jpg"), quality=95)
        img_qat.save(os.path.join(OUT_DIR, f"{name}_qat.jpg"), quality=95)

    # --- Detalle por imagen ---
    print("\n" + "=" * 90)
    print("  DETALLE POR IMAGEN: scores maximos por clase")
    print("=" * 90)

    total_fp32 = total_ptq = total_qat = 0

    for s in summary:
        name = s['name']
        fp32_dets, ptq_dets, qat_dets = s['fp32_dets'], s['ptq_dets'], s['qat_dets']
        total_fp32 += len(fp32_dets)
        total_ptq += len(ptq_dets)
        total_qat += len(qat_dets)

        print(f"\n--- {name} --- (FP32:{len(fp32_dets)} | PTQ:{len(ptq_dets)} | QAT:{len(qat_dets)})")

        # Agrupar por clase (max score)
        def group_by_class(dets):
            by_cls = {}
            for d in dets:
                cn = COCO_CLASSES[d['class']]
                if cn not in by_cls or d['score'] > by_cls[cn]:
                    by_cls[cn] = d['score']
            return by_cls

        fp32_cls = group_by_class(fp32_dets)
        ptq_cls = group_by_class(ptq_dets)
        qat_cls = group_by_class(qat_dets)

        all_cls = sorted(set(fp32_cls) | set(ptq_cls) | set(qat_cls))
        if all_cls:
            print(f"  {'Clase':<16} {'FP32':>7} {'PTQ':>7} {'QAT':>7}  Nota")
            print(f"  {'-'*58}")
            for cls in all_cls:
                f = fp32_cls.get(cls, 0)
                p = ptq_cls.get(cls, 0)
                q = qat_cls.get(cls, 0)
                note = ""
                if f > 0 and p == 0 and q > 0:
                    note = " << QAT recupera!"
                elif f > 0 and p == 0 and q == 0:
                    note = " << ambos INT8 pierden"
                elif f > 0 and p > 0 and q > 0:
                    if abs(q - f) < abs(p - f):
                        note = " << QAT mas preciso"
                elif f == 0 and (p > 0 or q > 0):
                    note = " << falso positivo"
                print(f"  {cls:<16} {f:>6.1%} {p:>6.1%} {q:>6.1%}  {note}")

    # --- Resumen global ---
    print("\n" + "=" * 90)
    print("  RESUMEN GLOBAL")
    print("=" * 90)

    # Contar recuperaciones del QAT
    recovered = 0
    total_lost_ptq = 0
    for s in summary:
        fp32_cls = set(COCO_CLASSES[d['class']] for d in s['fp32_dets'])
        ptq_cls = set(COCO_CLASSES[d['class']] for d in s['ptq_dets'])
        qat_cls = set(COCO_CLASSES[d['class']] for d in s['qat_dets'])
        lost_ptq = fp32_cls - ptq_cls
        total_lost_ptq += len(lost_ptq)
        for cls in lost_ptq:
            if cls in qat_cls:
                recovered += 1

    print(f"""
  Detecciones totales:
    FP32:     {total_fp32:>4}  (referencia)
    INT8-PTQ: {total_ptq:>4}  ({(total_ptq/max(total_fp32,1)-1)*100:+.1f}%)
    INT8-QAT: {total_qat:>4}  ({(total_qat/max(total_fp32,1)-1)*100:+.1f}%)

  Clases perdidas por PTQ que QAT recupera: {recovered}/{total_lost_ptq}

  mAP oficial (COCO val2017):
    FP32:     0.220 mAP  (referencia)
    INT8-PTQ: 0.136 mAP  (-38.2%)
    INT8-QAT: 0.210 mAP  (-4.5%)  << mucho mejor

  Conclusion:
    QAT recupera gran parte de la accuracy perdida por PTQ.
    Los pesos fueron RE-ENTRENADOS con simulacion de cuantizacion,
    haciendo que la red sea robusta al redondeo INT8.

  Imagenes guardadas en: {OUT_DIR}
""")


if __name__ == "__main__":
    main()
