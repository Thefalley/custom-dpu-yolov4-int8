#!/usr/bin/env python3
"""
dump_layer_outputs.py — Captura y guarda los tensores intermedios de cada capa
de la pipeline yolov4_int8_qop.onnx.

Para cada capa genera:
  - Estadisticas numericas (min, max, mean, std, % saturados a +-127)
  - Visualizacion PNG de los feature maps (grid de canales)

Salidas:
  workspace/results/layer_outputs/
  ├── pipeline_stats.json        <- estadisticas de todas las capas
  ├── pipeline_summary.txt       <- tabla resumen legible
  ├── layer_tensors.npz          <- tensores en bruto de todas las capas
  ├── detection_result.jpg       <- imagen con bounding boxes
  ├── layer_texts/               <- un .txt por capa con stats + valores
  │   ├── layer_000_GraphOutput.txt
  │   ├── layer_001_GraphOutput.txt
  │   └── ...
  └── feature_maps/
      ├── 000_Transpose_*.png
      ├── 001_QuantizeLinear_*.png
      ├── 002_QLinearConv_*.png
      └── ...

Uso:
  python dump_layer_outputs.py [imagen.jpg]
  (por defecto usa la primera imagen en workspace/results/images_src/)
"""

import os
import sys
import copy
import json
import warnings
import time

warnings.filterwarnings("ignore")

import numpy as np
import cv2
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

# ── rutas ──────────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\project\vitis-ai\workspace\models\custom\yolov4_int8_qop.onnx"
IMAGES_DIR = r"C:\project\vitis-ai\workspace\results\images_src"
OUT_DIR    = r"C:\project\vitis-ai\workspace\results\layer_outputs"
FMAP_DIR   = os.path.join(OUT_DIR, "feature_maps")
TEXT_DIR   = os.path.join(OUT_DIR, "layer_texts")
os.makedirs(FMAP_DIR, exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)

INPUT_H, INPUT_W = 416, 416
MAX_CHANNELS_VIS = 32   # canales maximos a mostrar en el grid PNG
GRID_CELL_PX     = 48   # tamano de cada celda en el grid

# Ops cuyos outputs son INT8 vs FLOAT
INT8_OPS  = {"QLinearConv", "QLinearLeakyRelu", "QLinearAdd",
             "QLinearConcat", "QuantizeLinear", "MaxPool"}
FLOAT_OPS = {"DequantizeLinear"}


# ── preproceso letterbox ───────────────────────────────────────────────────────
def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]
    scale  = min(INPUT_H / orig_h, INPUT_W / orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded  = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
    pad_y   = (INPUT_H - new_h) // 2
    pad_x   = (INPUT_W - new_w) // 2
    padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    blob = padded.astype(np.float32) / 255.0
    return np.expand_dims(blob, 0)   # (1, 416, 416, 3)


# ── construir modelo con todos los outputs intermedios ─────────────────────────
def build_full_output_model(model_path):
    model = onnx.load(model_path)
    model2 = copy.deepcopy(model)
    graph  = model2.graph

    existing_out = set(o.name for o in graph.output)
    init_names   = set(i.name for i in graph.initializer)

    node_info = []   # (idx, op_type, out_name, dtype_enum)

    for idx, node in enumerate(graph.node):
        for out_name in node.output:
            if not out_name or out_name in existing_out or out_name in init_names:
                continue
            if node.op_type in INT8_OPS:
                dtype = TensorProto.INT8
            elif node.op_type in FLOAT_OPS:
                dtype = TensorProto.FLOAT
            elif node.op_type == "Transpose":
                dtype = TensorProto.FLOAT if "quantized" not in out_name else TensorProto.INT8
            elif node.op_type == "Resize":
                dtype = TensorProto.INT8
            else:
                dtype = TensorProto.FLOAT
            graph.output.append(
                helper.make_tensor_value_info(out_name, dtype, None)
            )
            existing_out.add(out_name)
            node_info.append((idx, node.op_type, out_name, dtype))

    return model2, node_info


# ── guardar texto plano por capa ──────────────────────────────────────────────
def save_layer_text(tensor, layer_idx, op_type, tensor_name, save_path):
    arr   = tensor.squeeze(0)          # quitar batch: (C,H,W) o (H,W,C) o similar
    flat  = arr.flatten().astype(np.float32)
    lines = []

    # Cabecera
    lines.append(f"=== Layer {layer_idx:03d} — {op_type} ===")
    lines.append(f"Tensor name : {tensor_name}")
    lines.append(f"Shape batch : {list(tensor.shape)}")
    lines.append(f"Shape data  : {list(arr.shape)}")
    lines.append(f"Dtype       : {tensor.dtype}")
    lines.append(f"Elements    : {flat.size:,}")
    lines.append("")

    # Stats globales
    p5, p25, p50, p75, p95 = np.percentile(flat, [5, 25, 50, 75, 95])
    lines.append("--- Stats globales ---")
    lines.append(f"Min    : {flat.min():.4f}")
    lines.append(f"Max    : {flat.max():.4f}")
    lines.append(f"Mean   : {flat.mean():.4f}")
    lines.append(f"Std    : {flat.std():.4f}")
    lines.append(f"p5     : {p5:.4f}")
    lines.append(f"p25    : {p25:.4f}")
    lines.append(f"p50    : {p50:.4f}")
    lines.append(f"p75    : {p75:.4f}")
    lines.append(f"p95    : {p95:.4f}")
    if tensor.dtype == np.int8:
        sat_n = float((flat <= -127).mean() * 100)
        sat_p = float((flat >=  127).mean() * 100)
        zeros = float((flat ==    0).mean() * 100)
        lines.append(f"Sat -  : {sat_n:.2f}%  (valores == -128)")
        lines.append(f"Sat +  : {sat_p:.2f}%  (valores == +127)")
        lines.append(f"Ceros  : {zeros:.2f}%")
    lines.append("")

    # Stats por canal (si tensor tiene dimension de canales)
    # Normalizar a (C, *spatial) para iterar por canal
    if arr.ndim >= 2:
        # Detectar si es NCHW-style (C es el primero) o NHWC (C es el ultimo)
        # Heuristica: el eje mas grande suele ser C en redes profundas
        c_axis = int(np.argmax(arr.shape))
        n_ch   = arr.shape[c_axis]
        # Mover canal al frente
        arr_ch = np.moveaxis(arr, c_axis, 0)   # (C, ...)
        lines.append(f"--- Stats por canal ({n_ch} canales, eje {c_axis}) ---")
        lines.append(f"{'Ch':<6} {'Min':>8} {'Max':>8} {'Mean':>10} {'Std':>10} {'p50':>8}")
        lines.append(f"{'-'*6} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*8}")
        for ch in range(n_ch):
            ch_flat = arr_ch[ch].flatten().astype(np.float32)
            lines.append(
                f"{ch:<6} {ch_flat.min():>8.3f} {ch_flat.max():>8.3f} "
                f"{ch_flat.mean():>10.4f} {ch_flat.std():>10.4f} "
                f"{float(np.median(ch_flat)):>8.3f}"
            )
        lines.append("")

    # Valores del tensor
    MAX_VALUES = 10000
    lines.append(f"--- Valores ({min(flat.size, MAX_VALUES)} de {flat.size:,}) ---")
    vals = flat[:MAX_VALUES]
    if tensor.dtype == np.int8:
        # Mostrar como enteros
        vals_str = " ".join(str(int(v)) for v in vals)
    else:
        vals_str = " ".join(f"{v:.5f}" for v in vals)
    # Partir en lineas de ~100 caracteres
    chunk = 80
    tokens = vals_str.split()
    row, row_len = [], 0
    for tok in tokens:
        if row_len + len(tok) + 1 > chunk:
            lines.append(" ".join(row))
            row, row_len = [], 0
        row.append(tok)
        row_len += len(tok) + 1
    if row:
        lines.append(" ".join(row))
    if flat.size > MAX_VALUES:
        lines.append(f"... ({flat.size - MAX_VALUES:,} valores mas omitidos)")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── visualizar feature map como grid PNG ──────────────────────────────────────
def save_feature_map(tensor, save_path, title=""):
    """
    tensor: numpy array de cualquier forma con 1 batch.
    Soporta NCHW y NHWC. Muestra los primeros MAX_CHANNELS_VIS canales.
    """
    arr = tensor.squeeze(0)   # quitar batch

    # Normalizar a NHWC si hace falta (detectar por forma)
    if arr.ndim == 3:
        # Puede ser (C, H, W) o (H, W, C)
        if arr.shape[0] <= arr.shape[-1]:   # heuristica: C suele ser grande
            arr = arr.transpose(1, 2, 0)    # CHW -> HWC
    elif arr.ndim == 1:
        # vector 1D: mostrar como imagen de ancho variable
        arr = arr.reshape(1, -1)
        arr = np.tile(arr, (GRID_CELL_PX, 1))
        arr = arr[:, :, np.newaxis]
    elif arr.ndim == 2:
        arr = arr[:, :, np.newaxis]

    if arr.ndim != 3:
        return   # forma no visualizable

    H, W, C = arr.shape
    n_show = min(C, MAX_CHANNELS_VIS)
    cols   = min(n_show, 8)
    rows   = (n_show + cols - 1) // cols

    cell_h = min(GRID_CELL_PX * 2, max(GRID_CELL_PX, H))
    cell_w = min(GRID_CELL_PX * 2, max(GRID_CELL_PX, W))

    canvas = np.zeros((rows * cell_h + 20, cols * cell_w, 3), dtype=np.uint8)

    for i in range(n_show):
        ch = arr[:, :, i].astype(np.float32)
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max > ch_min:
            ch = (ch - ch_min) / (ch_max - ch_min)
        else:
            ch = np.zeros_like(ch)
        ch_uint8 = (ch * 255).astype(np.uint8)
        ch_color = cv2.applyColorMap(ch_uint8, cv2.COLORMAP_VIRIDIS)
        ch_resized = cv2.resize(ch_color, (cell_w, cell_h))

        r, c = divmod(i, cols)
        canvas[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = ch_resized

        # Numero de canal
        cv2.putText(canvas, str(i),
                    (c * cell_w + 2, r * cell_h + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1)

    # Titulo
    if C > MAX_CHANNELS_VIS:
        info = f"{title}  shape={arr.shape}  mostrando {n_show}/{C} canales"
    else:
        info = f"{title}  shape={arr.shape}"
    cv2.putText(canvas, info[:90],
                (2, canvas.shape[0] - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

    cv2.imwrite(save_path, canvas)


# ── estadisticas de un tensor ──────────────────────────────────────────────────
def tensor_stats(arr):
    flat = arr.flatten().astype(np.float32)
    stats = {
        "shape":   list(arr.shape),
        "dtype":   str(arr.dtype),
        "min":     float(flat.min()),
        "max":     float(flat.max()),
        "mean":    float(flat.mean()),
        "std":     float(flat.std()),
        "numel":   int(flat.size),
    }
    if arr.dtype == np.int8:
        stats["pct_sat_neg"] = float((flat <= -127).mean() * 100)
        stats["pct_sat_pos"] = float((flat >=  127).mean() * 100)
        stats["pct_zero"]    = float((flat == 0).mean() * 100)
    return stats


# ── YOLO decode + NMS + dibujo de boxes ───────────────────────────────────────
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
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]
ANCHORS = np.array([
    [10,13],[16,30],[33,23],
    [30,61],[62,45],[59,119],
    [116,90],[156,198],[373,326],
], dtype=np.float32)
ANCHOR_MASK  = [[0,1,2],[3,4,5],[6,7,8]]
CONF_THRESH  = 0.30
IOU_THRESH   = 0.45
NUM_CLASSES  = len(COCO_CLASSES)
np.random.seed(42)
COLORS = (np.random.rand(NUM_CLASSES, 3) * 180 + 60).astype(int).tolist()


def _decode_scale(feat, anchors):
    B, gH, gW, _ = feat.shape
    na = len(anchors)
    feat = feat.reshape(B, gH, gW, na, 5 + NUM_CLASSES)
    box_xy   = 1.0 / (1.0 + np.exp(-feat[..., :2]))
    box_wh   = feat[..., 2:4]
    box_conf = 1.0 / (1.0 + np.exp(-feat[..., 4:5]))
    box_prob = 1.0 / (1.0 + np.exp(-feat[..., 5:]))
    gy, gx   = np.meshgrid(np.arange(gH), np.arange(gW), indexing="ij")
    grid_xy  = np.stack([gx, gy], axis=-1).reshape(1, gH, gW, 1, 2).astype(np.float32)
    box_xy   = (box_xy + grid_xy) / np.array([gW, gH], dtype=np.float32)
    box_wh   = np.exp(box_wh) * anchors.reshape(1,1,1,na,2) / np.array([416,416], dtype=np.float32)
    xmin = (box_xy[...,0] - box_wh[...,0]/2)[..., np.newaxis]
    ymin = (box_xy[...,1] - box_wh[...,1]/2)[..., np.newaxis]
    xmax = (box_xy[...,0] + box_wh[...,0]/2)[..., np.newaxis]
    ymax = (box_xy[...,1] + box_wh[...,1]/2)[..., np.newaxis]
    scores = box_conf * box_prob
    boxes  = np.concatenate([xmin, ymin, xmax, ymax], axis=-1)
    return boxes.reshape(-1, 4), scores.reshape(-1, NUM_CLASSES)


def _nms(all_boxes, all_scores):
    mask   = all_scores.max(axis=1) > CONF_THRESH
    boxes, scores = all_boxes[mask], all_scores[mask]
    if len(boxes) == 0:
        return []
    class_ids = scores.argmax(axis=1)
    confs     = scores.max(axis=1)
    results   = []
    for cls in np.unique(class_ids):
        idx  = np.where(class_ids == cls)[0]
        b, c = boxes[idx], confs[idx]
        xywh = [[float(b[i,0]),float(b[i,1]),
                  float(b[i,2]-b[i,0]),float(b[i,3]-b[i,1])] for i in range(len(b))]
        keep = cv2.dnn.NMSBoxes(xywh, c.tolist(), CONF_THRESH, IOU_THRESH)
        if len(keep):
            for k in (keep.flatten() if isinstance(keep, np.ndarray) else keep):
                results.append({"class_id": int(cls), "class": COCO_CLASSES[int(cls)],
                                 "conf": float(c[k]), "box": boxes[idx[k]].tolist()})
    return sorted(results, key=lambda x: -x["conf"])


def _run_detection(img_bgr, out_map, orig_out_names):
    """Decodifica los 3 feature maps de salida y guarda la imagen con boxes."""
    orig_h, orig_w = img_bgr.shape[:2]
    scale  = min(416 / orig_h, 416 / orig_w)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    pad_x  = (416 - new_w) // 2
    pad_y  = (416 - new_h) // 2

    # Los 3 outputs originales vienen como float32 (tras DequantizeLinear)
    outputs = [out_map[n] for n in orig_out_names if n in out_map]
    sorted_outs = sorted(outputs, key=lambda x: x.shape[1] * x.shape[2], reverse=True)

    all_boxes, all_scores = [], []
    for i, feat in enumerate(sorted_outs):
        b, s = _decode_scale(feat, ANCHORS[ANCHOR_MASK[i]])
        all_boxes.append(b)
        all_scores.append(s)

    dets = _nms(np.vstack(all_boxes), np.vstack(all_scores))

    img = img_bgr.copy()
    for d in dets:
        xmin, ymin, xmax, ymax = d["box"]
        x1 = int((xmin * 416 - pad_x) / new_w * orig_w)
        y1 = int((ymin * 416 - pad_y) / new_h * orig_h)
        x2 = int((xmax * 416 - pad_x) / new_w * orig_w)
        y2 = int((ymax * 416 - pad_y) / new_h * orig_h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(orig_w - 1, x2), min(orig_h - 1, y2)
        color = COLORS[d["class_id"]]
        label = f"{d['class']} {d['conf']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    print(f"  {len(dets)} detecciones (conf > {CONF_THRESH}):")
    for d in dets:
        print(f"    {d['class']:<22} {d['conf']:.3f}")

    out_path = os.path.join(OUT_DIR, "detection_result.jpg")
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_path


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    # Seleccionar imagen de entrada
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        img_path = sys.argv[1]
    else:
        imgs = sorted([
            f for f in os.listdir(IMAGES_DIR)
            if f.lower().endswith(".jpg")
        ])
        if not imgs:
            print(f"ERROR: no hay imagenes en {IMAGES_DIR}")
            sys.exit(1)
        img_path = os.path.join(IMAGES_DIR, imgs[0])

    print("=" * 72)
    print("  YOLOv4 INT8 QLinearConv — Dump completo de capas")
    print(f"  Modelo : {MODEL_PATH}")
    print(f"  Imagen : {img_path}")
    print(f"  Salida : {OUT_DIR}")
    print("=" * 72)

    # Preprocesar imagen
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"ERROR: no se pudo leer {img_path}")
        sys.exit(1)
    blob = preprocess(img_bgr)
    print(f"\nImagen: {img_bgr.shape[1]}x{img_bgr.shape[0]}  ->  blob {blob.shape}\n")

    # Construir modelo con todos los outputs
    print("Construyendo modelo con outputs intermedios...")
    model_full, node_info = build_full_output_model(MODEL_PATH)
    print(f"  {len(node_info) + 3} outputs totales (263 nodos + 3 outputs originales)\n")

    # Crear sesion ONNX Runtime
    print("Cargando sesion ONNX Runtime...")
    sess = ort.InferenceSession(
        model_full.SerializeToString(),
        providers=["CPUExecutionProvider"]
    )

    # Obtener nombres de todos los outputs en orden
    all_out_names = [o.name for o in sess.get_outputs()]

    # Ejecutar inferencia
    print("Ejecutando pipeline completa...")
    t0 = time.perf_counter()
    all_outputs = sess.run(None, {"image_input:0": blob})
    t1 = time.perf_counter()
    print(f"  Tiempo: {(t1 - t0) * 1000:.0f} ms\n")

    # Construir mapa nombre->tensor y nombre->op
    out_map  = {name: tensor for name, tensor in zip(all_out_names, all_outputs)}
    op_map   = {}
    for idx, op_type, out_name, _ in node_info:
        op_map[out_name] = (idx, op_type)
    # Outputs originales del modelo (3 finales)
    orig_graph = onnx.load(MODEL_PATH).graph
    orig_out_names = [o.name for o in orig_graph.output]
    for name in orig_out_names:
        op_map.setdefault(name, (-1, "GraphOutput"))

    # Construir lista ordenada: primero los intermedios en orden de nodo,
    # luego los 3 outputs del grafo
    ordered = [(idx, op_type, name) for name, (idx, op_type) in op_map.items()]
    ordered.sort(key=lambda x: x[0])

    # Procesar y guardar
    all_stats   = []
    tensor_dict = {}   # clave -> numpy array, para el .npz final
    summary_lines = []
    header = f"{'#':<4} {'Op':<22} {'Shape':<28} {'Dtype':<8} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}"
    summary_lines.append(header)
    summary_lines.append("-" * len(header))

    print(f"Guardando feature maps y estadisticas ({len(ordered)} capas)...")
    print(header)
    print("-" * len(header))

    for i, (node_idx, op_type, out_name) in enumerate(ordered):
        if out_name not in out_map:
            continue
        tensor = out_map[out_name]
        stats  = tensor_stats(tensor)
        stats["node_idx"] = node_idx
        stats["op_type"]  = op_type
        stats["name"]     = out_name
        all_stats.append(stats)

        shape_str = str(stats["shape"])
        line = (f"{i:<4} {op_type:<22} {shape_str:<28} {stats['dtype']:<8} "
                f"{stats['min']:>8.3f} {stats['max']:>8.3f} "
                f"{stats['mean']:>8.3f} {stats['std']:>8.3f}")
        summary_lines.append(line)
        print(line)

        # Acumular tensor para el .npz
        tensor_dict[f"layer_{i:03d}_{op_type}"] = tensor

        # Guardar texto plano con stats + valores
        txt_name = f"layer_{i:03d}_{op_type}.txt"
        save_layer_text(tensor, i, op_type, out_name,
                        os.path.join(TEXT_DIR, txt_name))

        # Guardar feature map PNG para tensores espaciales
        if tensor.ndim >= 3 and tensor.size > 1:
            safe_name = out_name.replace("/", "_").replace(":", "_").replace("\\", "_")[:60]
            png_name  = f"{i:03d}_{op_type}_{safe_name}.png"
            save_feature_map(tensor,
                             os.path.join(FMAP_DIR, png_name),
                             title=f"[{i}] {op_type}")

    # Guardar tensores en .npz comprimido
    npz_path = os.path.join(OUT_DIR, "layer_tensors.npz")
    np.savez_compressed(npz_path, **tensor_dict)

    # Guardar JSON con estadisticas
    stats_path = os.path.join(OUT_DIR, "pipeline_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)

    # Guardar resumen texto
    summary_path = os.path.join(OUT_DIR, "pipeline_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"YOLOv4 INT8 QLinearConv — Pipeline layer dump\n")
        f.write(f"Modelo : {MODEL_PATH}\n")
        f.write(f"Imagen : {img_path}\n\n")
        f.write("\n".join(summary_lines))

    # ── Deteccion final con bounding boxes ────────────────────────────────────
    print("\nDecodificando detecciones y pintando bounding boxes...")
    det_path = _run_detection(img_bgr, out_map, orig_out_names)
    print(f"  Deteccion guardada: {det_path}")

    print(f"\n{'=' * 72}")
    print(f"  Listo. {len(all_stats)} capas procesadas.")
    print(f"  Stats JSON  : {stats_path}")
    print(f"  Resumen txt : {summary_path}")
    print(f"  Tensores npz: {npz_path}  ({len(tensor_dict)} arrays)")
    print(f"  Textos capa : {TEXT_DIR}  ({len(os.listdir(TEXT_DIR))} ficheros)")
    print(f"  Feature maps: {FMAP_DIR}  ({len(os.listdir(FMAP_DIR))} PNGs)")
    print(f"  Deteccion   : {det_path}")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
