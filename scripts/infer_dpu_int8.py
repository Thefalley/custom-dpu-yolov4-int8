#!/usr/bin/env python3
"""
infer_dpu_int8.py — Inferencia YOLOv4-416 usando NUESTRA DPU INT8

Ejecuta la red completa en enteros puros (como haria el FPGA),
decodifica las 3 cabezas YOLO, y dibuja bounding boxes.

NO usa ONNX Runtime. Usa las primitivas de numpy_ref.py.

Uso:
  python infer_dpu_int8.py
"""

import os
import sys
import json
import time
import math
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from numpy_ref import (
    read_tensor, parse_params, compute_multiplier_shift,
    quantize_linear, qlinear_conv, qlinear_leaky_relu,
    qlinear_add, qlinear_concat, maxpool, resize_nearest,
    GOLDEN_DIR,
)

# =============================================================================
# CONFIGURACION
# =============================================================================

GRAPH_PATH = os.path.join(os.path.dirname(__file__),
                          '..', 'results', 'graph_connectivity.json')
IMG_DIR    = os.path.join(os.path.dirname(__file__),
                          '..', 'results', 'images_src')
OUT_DIR    = os.path.join(os.path.dirname(__file__),
                          '..', 'results', 'dpu_detections')
os.makedirs(OUT_DIR, exist_ok=True)

INPUT_SHAPE = (416, 416)
CONF_THRESH = 0.25
IOU_THRESH  = 0.45
NUM_CLASSES = 80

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

ANCHORS = np.array([
    [10,13],  [16,30],  [33,23],
    [30,61],  [62,45],  [59,119],
    [116,90], [156,198],[373,326],
], dtype=np.float32)
ANCHOR_MASK = [[0,1,2], [3,4,5], [6,7,8]]

np.random.seed(42)
COLORS = (np.random.rand(NUM_CLASSES, 3) * 180 + 60).astype(int).tolist()


# =============================================================================
# PRECOMPUTO DE PARAMETROS (se hace 1 vez, en el ARM)
# =============================================================================

def precompute_layer_params():
    """
    Lee los params de todas las capas y convierte las escalas float
    a enteros (M0, n). Esto se hace UNA vez al cargar el modelo.
    Devuelve un dict: layer_idx -> dict con M0, n, zp, etc.
    """
    params = {}
    for idx in range(5, 263):
        d = None
        for name in os.listdir(GOLDEN_DIR):
            if name.startswith(f'layer_{idx:03d}_'):
                d = os.path.join(GOLDEN_DIR, name)
                break
        if not d:
            continue

        op = os.path.basename(d).split('_', 2)[2]
        p = parse_params(os.path.join(d, 'params.txt'))
        entry = {'op': op, 'dir': d}

        if op == 'QLinearConv':
            M = p['x_scale'] * p['w_scale'] / p['y_scale']
            M0, n, _ = compute_multiplier_shift(M)
            entry.update({
                'x_zp': int(p['x_zero_point']), 'w_zp': int(p['w_zero_point']),
                'y_zp': int(p['y_zero_point']), 'M0': M0, 'n': n,
                'strides': p['strides'], 'pads': p['pads'], 'dilations': p['dilations'],
            })
        elif op == 'QLinearLeakyRelu':
            Mp = p['x_scale'] / p['y_scale']
            Mn = p['alpha'] * p['x_scale'] / p['y_scale']
            M0p, np_, _ = compute_multiplier_shift(Mp)
            M0n, nn_, _ = compute_multiplier_shift(Mn)
            entry.update({
                'x_zp': int(p['x_zero_point']), 'y_zp': int(p['y_zero_point']),
                'M0_pos': M0p, 'n_pos': np_, 'M0_neg': M0n, 'n_neg': nn_,
            })
        elif op == 'QLinearAdd':
            entry.update({
                'a_scale': p['init_1'], 'a_zp': int(p['init_2']),
                'b_scale': p['init_4'], 'b_zp': int(p['init_5']),
                'y_scale': p['init_6'], 'y_zp': int(p['init_7']),
            })
        elif op == 'QLinearConcat':
            entry.update({
                'a_scale': p['init_3'], 'a_zp': int(p['init_4']),
                'b_scale': p['init_6'], 'b_zp': int(p['init_7']),
                'y_scale': p['init_0'], 'y_zp': int(p['init_1']),
            })
        elif op == 'MaxPool':
            entry.update({
                'kernel_shape': p['kernel_shape'], 'strides': p['strides'], 'pads': p['pads'],
            })
        # Resize y Transpose no necesitan params extra, pero hay que incluirlos

        params[idx] = entry
    return params


# =============================================================================
# PREPROCESO (ARM)
# =============================================================================

def preprocess(img_bgr):
    """Letterbox resize + normalizar + Transpose + QuantizeLinear."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]

    scale = min(INPUT_SHAPE[0] / orig_h, INPUT_SHAPE[1] / orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = np.full((INPUT_SHAPE[0], INPUT_SHAPE[1], 3), 128, dtype=np.uint8)
    pad_y = (INPUT_SHAPE[0] - new_h) // 2
    pad_x = (INPUT_SHAPE[1] - new_w) // 2
    padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized

    # Normalizar a [0,1] float32
    blob = padded.astype(np.float32) / 255.0  # [416,416,3] NHWC

    # Transpose NHWC -> NCHW
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]  # [1,3,416,416]

    # QuantizeLinear: mismos parametros que capa 004
    x_scale = 0.00392157
    x_zp = -128
    x_int8 = quantize_linear(blob, x_scale, x_zp)

    return x_int8, orig_h, orig_w, scale, pad_x, pad_y, x_scale, x_zp


# =============================================================================
# EJECUTAR DPU (FPGA, todo enteros)
# =============================================================================

def run_dpu(x_int8, graph, layer_params):
    """
    Ejecuta las 258 capas en cascada con aritmetica entera.
    Devuelve las 3 cabezas de deteccion como int8.
    """
    # Almacen de activaciones (simula DDR)
    activations = {4: x_int8}

    for idx in range(5, 263):
        conn = graph.get(str(idx))
        if conn is None:
            continue
        lp = layer_params.get(idx)
        if lp is None:
            continue

        op = lp['op']
        src_a = conn['input_a']
        x = activations[src_a]

        if op == 'QLinearConv':
            w = read_tensor(os.path.join(lp['dir'], 'weights.txt'))
            bias = read_tensor(os.path.join(lp['dir'], 'bias.txt'))
            result = qlinear_conv(x, w, bias, lp['x_zp'], lp['w_zp'], lp['y_zp'],
                                  lp['M0'], lp['n'], lp['strides'], lp['pads'], lp['dilations'])

        elif op == 'QLinearLeakyRelu':
            result = qlinear_leaky_relu(x, lp['x_zp'], lp['y_zp'],
                                        lp['M0_pos'], lp['n_pos'], lp['M0_neg'], lp['n_neg'])

        elif op == 'QLinearAdd':
            x2 = activations[conn['input_b']]
            result = qlinear_add(x, x2, lp['a_scale'], lp['a_zp'],
                                 lp['b_scale'], lp['b_zp'], lp['y_scale'], lp['y_zp'])

        elif op == 'QLinearConcat':
            if conn.get('input_c') is not None:
                # SPP 4-input concat
                x2 = activations[conn['input_b']]
                x3 = activations[conn['input_c']]
                x4 = activations[conn['input_d']]
                result = np.concatenate([x, x2, x3, x4], axis=1)
            else:
                x2 = activations[conn['input_b']]
                result = qlinear_concat(x, x2, lp['a_scale'], lp['a_zp'],
                                        lp['b_scale'], lp['b_zp'], lp['y_scale'], lp['y_zp'])

        elif op == 'MaxPool':
            result = maxpool(x, lp['kernel_shape'], lp['strides'], lp['pads'])

        elif op == 'Resize':
            result = resize_nearest(x)

        elif op == 'Transpose':
            result = np.transpose(x, (0, 2, 3, 1))

        else:
            result = x

        activations[idx] = result

        # Liberar activaciones que ya no se necesitan (ahorro de RAM)
        # Mantener las que aun son input de alguna capa futura + las 3 cabezas
        keep_always = {232, 248, 262}  # cabezas de deteccion
        if idx > 10 and idx % 20 == 0:
            needed = set(keep_always)
            for fi in range(idx + 1, 263):
                fc = graph.get(str(fi))
                if fc:
                    if isinstance(fc['input_a'], int): needed.add(fc['input_a'])
                    if fc.get('input_b') and isinstance(fc['input_b'], int): needed.add(fc['input_b'])
                    if fc.get('input_c') and isinstance(fc['input_c'], int): needed.add(fc['input_c'])
                    if fc.get('input_d') and isinstance(fc['input_d'], int): needed.add(fc['input_d'])
            for k in list(activations.keys()):
                if k < idx and k not in needed:
                    del activations[k]

    # Las 3 cabezas: Transpose outputs (NHWC)
    head_52 = activations[232]  # [1,52,52,255] int8
    head_26 = activations[248]  # [1,26,26,255] int8
    head_13 = activations[262]  # [1,13,13,255] int8

    return head_52, head_26, head_13


# =============================================================================
# DEQUANTIZE + DECODE YOLO (ARM, post-proceso)
# =============================================================================

def dequantize(tensor_int8, scale, zp):
    """int8 -> float32 (ARM post-proceso)."""
    return (tensor_int8.astype(np.float32) - float(zp)) * float(scale)


def decode_scale(feat, anchors):
    """feat: (1, gH, gW, 255) float32 -> boxes, scores."""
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
    box_wh = np.exp(box_wh) * anchors.reshape(1,1,1,na,2) / np.array([416, 416], dtype=np.float32)

    xmin = (box_xy[...,0] - box_wh[...,0]/2)[..., np.newaxis]
    ymin = (box_xy[...,1] - box_wh[...,1]/2)[..., np.newaxis]
    xmax = (box_xy[...,0] + box_wh[...,0]/2)[..., np.newaxis]
    ymax = (box_xy[...,1] + box_wh[...,1]/2)[..., np.newaxis]

    scores = box_conf * box_prob
    boxes  = np.concatenate([xmin, ymin, xmax, ymax], axis=-1)
    return boxes.reshape(-1, 4), scores.reshape(-1, NUM_CLASSES)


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
                    "box":      boxes[idx[k]].tolist(),
                })
    return sorted(results, key=lambda x: -x["conf"])


def draw_detections(img_bgr, detections, orig_h, orig_w, scale, pad_x, pad_y):
    img = img_bgr.copy()
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    for d in detections:
        xmin, ymin, xmax, ymax = d["box"]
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


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 65)
    print("  YOLOv4-416 INT8 — Inferencia con DPU entera (sin ONNX RT)")
    print("=" * 65)

    # Cargar grafo
    with open(GRAPH_PATH) as f:
        graph = json.load(f)

    # Precomputar parametros (ARM, 1 vez)
    print("\n  Precomputando M0/n para 258 capas...")
    t0 = time.time()
    layer_params = precompute_layer_params()
    print(f"  Listo en {time.time()-t0:.1f}s")

    # Obtener escalas de salida para dequantize
    # Las cabezas son: capa 230 (52x52), 246 (26x26), 261 (13x13)
    # Sus outputs van por Transpose (232, 248, 262) sin cambiar escala
    head_scales = {}
    for conv_idx in [230, 246, 261]:
        p = parse_params(os.path.join(layer_params[conv_idx]['dir'], 'params.txt'))
        head_scales[conv_idx] = (p['y_scale'], int(p['y_zero_point']))

    # Todas las imagenes del directorio
    images = {}
    for fname in sorted(os.listdir(IMG_DIR)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            name = os.path.splitext(fname)[0]
            images[name] = os.path.join(IMG_DIR, fname)

    for name, path in images.items():
        if not os.path.exists(path):
            print(f"\n  {name}: imagen no encontrada, saltando")
            continue

        print(f"\n{'='*65}")
        print(f"  Imagen: {name}")
        img_bgr = cv2.imread(path)
        print(f"  Tamano: {img_bgr.shape[1]}x{img_bgr.shape[0]}")

        # ARM: preprocesar
        print("  ARM: preprocesando (resize, quantize)...")
        x_int8, orig_h, orig_w, scale, pad_x, pad_y, _, _ = preprocess(img_bgr)
        print(f"  Entrada DPU: {x_int8.shape} int8")

        # FPGA: ejecutar 258 capas INT8
        print("  DPU: ejecutando 258 capas en enteros puros...")
        t_dpu = time.time()
        head_52, head_26, head_13 = run_dpu(x_int8, graph, layer_params)
        dt = time.time() - t_dpu
        print(f"  DPU: listo en {dt:.1f}s")
        print(f"  Cabezas: {head_52.shape} {head_26.shape} {head_13.shape}")

        # ARM: dequantize + decode
        print("  ARM: dequantize + YOLO decode...")
        heads_float = []
        for head_int8, conv_idx in [(head_52, 230), (head_26, 246), (head_13, 261)]:
            y_scale, y_zp = head_scales[conv_idx]
            heads_float.append(dequantize(head_int8, y_scale, y_zp))

        # Decode 3 escalas
        all_boxes, all_scores = [], []
        for i, feat in enumerate(heads_float):
            anch = ANCHORS[ANCHOR_MASK[i]]
            boxes, scores = decode_scale(feat, anch)
            all_boxes.append(boxes)
            all_scores.append(scores)

        all_boxes  = np.vstack(all_boxes)
        all_scores = np.vstack(all_scores)

        dets = nms(all_boxes, all_scores)
        print(f"  Detecciones (conf>{CONF_THRESH}): {len(dets)}")
        for d in dets[:15]:
            print(f"    {d['class']:<20} conf={d['conf']:.3f}")

        # Dibujar y guardar
        result = draw_detections(img_bgr, dets, orig_h, orig_w, scale, pad_x, pad_y)
        out_path = os.path.join(OUT_DIR, f"dpu_{name}.jpg")
        cv2.imwrite(out_path, result, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  Guardada: {out_path}")

    print(f"\n{'='*65}")
    print(f"  Imagenes en: {OUT_DIR}")
    print("=" * 65)


if __name__ == '__main__':
    main()
