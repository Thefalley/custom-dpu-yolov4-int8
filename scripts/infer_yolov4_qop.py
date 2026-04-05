#!/usr/bin/env python3
"""
Inferencia YOLOv4-416 INT8 QOperator con ONNX Runtime.
Modelo: yolov4_int8_qop.onnx  (QLinearConv, int8 genuino)
Descarga 6 imagenes COCO, corre inferencia y guarda resultados en:
  C:/project/vitis-ai/workspace/results/infer_boxes/qop_<nombre>.jpg
"""

import os
import urllib.request
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image

# ── rutas ──────────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\project\vitis-ai\workspace\models\custom\yolov4_int8_qop.onnx"
OUT_DIR    = r"C:\project\vitis-ai\workspace\results\infer_boxes"
os.makedirs(OUT_DIR, exist_ok=True)

# ── imagenes de test (COCO val2017 publicas) ──────────────────────────────────
TEST_IMAGES = {
    "personas_calle":  "http://images.cocodataset.org/val2017/000000080340.jpg",
    "trafico":         "http://images.cocodataset.org/val2017/000000289343.jpg",
    "cocina":          "http://images.cocodataset.org/val2017/000000037777.jpg",
    "caballos":        "http://images.cocodataset.org/val2017/000000252219.jpg",
    "autobus":         "http://images.cocodataset.org/val2017/000000087038.jpg",
    "gatos_sofa":      "http://images.cocodataset.org/val2017/000000039769.jpg",
}

# ── COCO 80 clases ────────────────────────────────────────────────────────────
COCO_CLASSES = [
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "sofa","pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush",
]
NUM_CLASSES = len(COCO_CLASSES)

# ── anchors YOLOv4 ────────────────────────────────────────────────────────────
ANCHORS = np.array([
    [10,13],  [16,30],  [33,23],    # escala 52x52  (feat[0])
    [30,61],  [62,45],  [59,119],   # escala 26x26  (feat[1])
    [116,90], [156,198],[373,326],  # escala 13x13  (feat[2])
], dtype=np.float32)
ANCHOR_MASK = [[0,1,2], [3,4,5], [6,7,8]]

INPUT_SHAPE = (416, 416)
CONF_THRESH = 0.30
IOU_THRESH  = 0.45

np.random.seed(42)
COLORS = (np.random.rand(NUM_CLASSES, 3) * 180 + 60).astype(int).tolist()


# ── descarga de imagen ────────────────────────────────────────────────────────
def download_image(url, name):
    cache_path = os.path.join(OUT_DIR, f"cache_{name}.jpg")
    if os.path.exists(cache_path):
        print(f"  {name}: cargando desde cache")
        return cv2.imread(cache_path)
    print(f"  {name}: descargando... ", end="", flush=True)
    try:
        urllib.request.urlretrieve(url, cache_path)
        img = cv2.imread(cache_path)
        print(f"OK ({img.shape[1]}x{img.shape[0]})")
        return img
    except Exception as e:
        print(f"ERROR: {e}")
        return None


# ── preproceso letterbox ──────────────────────────────────────────────────────
def preprocess(img_bgr):
    """BGR uint8 → float32 NHWC (1,416,416,3) RGB [0..1] con letterbox gris 128."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]

    scale = min(INPUT_SHAPE[0] / orig_h, INPUT_SHAPE[1] / orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded  = np.full((INPUT_SHAPE[0], INPUT_SHAPE[1], 3), 128, dtype=np.uint8)
    pad_y   = (INPUT_SHAPE[0] - new_h) // 2
    pad_x   = (INPUT_SHAPE[1] - new_w) // 2
    padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized

    blob = padded.astype(np.float32) / 255.0
    blob = np.expand_dims(blob, 0)   # (1, 416, 416, 3)
    return blob, orig_h, orig_w, scale, pad_x, pad_y


# ── decode de una escala YOLO ─────────────────────────────────────────────────
def decode_scale(feat, anchors):
    """feat: (1, gH, gW, 255)  →  boxes (N,4) normalizadas, scores (N,80)"""
    B, gH, gW, _ = feat.shape
    na = len(anchors)

    feat = feat.reshape(B, gH, gW, na, 5 + NUM_CLASSES)

    box_xy   = 1.0 / (1.0 + np.exp(-feat[..., :2]))
    box_wh   = feat[..., 2:4]
    box_conf = 1.0 / (1.0 + np.exp(-feat[..., 4:5]))
    box_prob = 1.0 / (1.0 + np.exp(-feat[..., 5:]))

    gy, gx = np.meshgrid(np.arange(gH), np.arange(gW), indexing="ij")
    grid_xy = np.stack([gx, gy], axis=-1).reshape(1, gH, gW, 1, 2).astype(np.float32)

    box_xy = (box_xy + grid_xy) / np.array([gW, gH], dtype=np.float32)
    box_wh = np.exp(box_wh) * anchors.reshape(1,1,1,na,2) / np.array([INPUT_SHAPE[1], INPUT_SHAPE[0]], dtype=np.float32)

    xmin = (box_xy[...,0] - box_wh[...,0]/2)[..., np.newaxis]
    ymin = (box_xy[...,1] - box_wh[...,1]/2)[..., np.newaxis]
    xmax = (box_xy[...,0] + box_wh[...,0]/2)[..., np.newaxis]
    ymax = (box_xy[...,1] + box_wh[...,1]/2)[..., np.newaxis]

    scores = box_conf * box_prob  # (1, gH, gW, na, 80)
    boxes  = np.concatenate([xmin, ymin, xmax, ymax], axis=-1)
    return boxes.reshape(-1, 4), scores.reshape(-1, NUM_CLASSES)


# ── NMS ───────────────────────────────────────────────────────────────────────
def nms(all_boxes, all_scores):
    mask = all_scores.max(axis=1) > CONF_THRESH
    boxes  = all_boxes[mask]
    scores = all_scores[mask]
    if len(boxes) == 0:
        return []

    class_ids = scores.argmax(axis=1)
    confs     = scores.max(axis=1)

    results = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        b = boxes[idx]
        c = confs[idx]
        xywh = [[float(b[i,0]), float(b[i,1]),
                  float(b[i,2]-b[i,0]), float(b[i,3]-b[i,1])] for i in range(len(b))]
        keep = cv2.dnn.NMSBoxes(xywh, c.tolist(), CONF_THRESH, IOU_THRESH)
        if len(keep):
            for k in (keep.flatten() if isinstance(keep, np.ndarray) else keep):
                results.append({
                    "class_id": int(cls),
                    "class":    COCO_CLASSES[int(cls)],
                    "conf":     float(c[k]),
                    "box":      boxes[idx[k]].tolist(),  # [xmin,ymin,xmax,ymax] 0-1
                })
    return sorted(results, key=lambda x: -x["conf"])


# ── dibujar detecciones ───────────────────────────────────────────────────────
def draw_detections(img_bgr, detections, orig_h, orig_w, scale, pad_x, pad_y):
    img = img_bgr.copy()
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    for d in detections:
        xmin, ymin, xmax, ymax = d["box"]
        # desnormalizar 416×416 → quitar padding → imagen original
        px1 = xmin * INPUT_SHAPE[1]
        py1 = ymin * INPUT_SHAPE[0]
        px2 = xmax * INPUT_SHAPE[1]
        py2 = ymax * INPUT_SHAPE[0]

        x1 = int((px1 - pad_x) / new_w * orig_w)
        y1 = int((py1 - pad_y) / new_h * orig_h)
        x2 = int((px2 - pad_x) / new_w * orig_w)
        y2 = int((py2 - pad_y) / new_h * orig_h)

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(orig_w-1, x2), min(orig_h-1, y2)

        color = COLORS[d["class_id"]]
        label = f"{d['class']} {d['conf']:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
        cv2.putText(img, label, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
    return img


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  YOLOv4-416 INT8 QOperator — Inferencia con ONNX Runtime")
    print(f"  Modelo: {MODEL_PATH}")
    print("=" * 70)

    # Cargar sesion ONNX
    print("\n>>> Cargando modelo ONNX...")
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

    # Inspeccionar entradas/salidas
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    print(f"  Input : {in_name}  shape={sess.get_inputs()[0].shape}")
    for i, o in enumerate(sess.get_outputs()):
        print(f"  Output[{i}]: {o.name}  shape={o.shape}")

    # Determinar orden de salidas por tamano de feature map
    # Esperado: (1,52,52,255), (1,26,26,255), (1,13,13,255)
    print()

    print(">>> Descargando/cargando imagenes...")
    images = {}
    for name, url in TEST_IMAGES.items():
        img = download_image(url, name)
        if img is not None:
            images[name] = img

    if not images:
        print("ERROR: no hay imagenes disponibles")
        return

    print(f"\n>>> Ejecutando inferencia en {len(images)} imagenes...")
    print("-" * 70)

    import time

    for name, img_bgr in images.items():
        print(f"\n  [{name}]  {img_bgr.shape[1]}x{img_bgr.shape[0]}")

        blob, orig_h, orig_w, scale, pad_x, pad_y = preprocess(img_bgr)

        t0 = time.perf_counter()
        outputs = sess.run(out_names, {in_name: blob})
        t1 = time.perf_counter()
        print(f"    Tiempo inferencia: {(t1-t0)*1000:.0f} ms")
        print(f"    Shapes salida: {[o.shape for o in outputs]}")

        # Ordenar salidas por resolucion (descendente: 52>26>13)
        # La primera salida mas grande = anchors pequeños
        sorted_outs = sorted(outputs, key=lambda x: x.shape[1]*x.shape[2], reverse=True)

        all_boxes, all_scores = [], []
        for i, feat in enumerate(sorted_outs):
            anch = ANCHORS[ANCHOR_MASK[i]]
            boxes, scores = decode_scale(feat, anch)
            all_boxes.append(boxes)
            all_scores.append(scores)

        all_boxes  = np.vstack(all_boxes)
        all_scores = np.vstack(all_scores)

        dets = nms(all_boxes, all_scores)
        print(f"    Detecciones (conf>{CONF_THRESH}): {len(dets)}")
        for d in dets[:10]:
            print(f"      {d['class']:<20} conf={d['conf']:.3f}")

        result = draw_detections(img_bgr, dets, orig_h, orig_w, scale, pad_x, pad_y)
        out_path = os.path.join(OUT_DIR, f"qop_{name}.jpg")
        cv2.imwrite(out_path, result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"    Guardada: {out_path}")

    print("\n" + "=" * 70)
    print(f"  Imagenes guardadas en: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
