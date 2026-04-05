"""
Inferencia YOLOv4-416 con TensorFlow 2.x (compat v1)
Modelos:
  - float:     float/yolov4-leaky-416.pb
  - quantized: quantized/quantize_eval_model.pb

Info del README:
  input node : 'graph/image_input:0'  (RGB, 416x416, /255)
  output nodes: 'graph/conv2d_109/BiasAdd:0'
                'graph/conv2d_101/BiasAdd:0'
                'graph/conv2d_93/BiasAdd:0'
  anchors: 10,13, 16,30, 33,23, 30,61, 62,45, 59,119, 116,90, 156,198, 373,326
"""

import os
import sys
import urllib.request
import numpy as np
import cv2
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

# ── rutas ─────────────────────────────────────────────────────────────────────
MODEL_DIR = r"C:\project\vitis-ai\workspace\models\zoo\tf_yolov4-416_3.5\tf_yolov4-416_3.5"
FLOAT_PB  = os.path.join(MODEL_DIR, "float",     "yolov4-leaky-416.pb")
QUANT_PB  = os.path.join(MODEL_DIR, "quantized", "quantize_eval_model.pb")
OUT_DIR   = r"C:\project\vitis-ai\workspace\results\infer_boxes"
os.makedirs(OUT_DIR, exist_ok=True)

# imagen de muestra incluida en el modelo (gif → primer fotograma)
SAMPLE_GIF = os.path.join(MODEL_DIR, "code", "assets", "tracking.gif")

INPUT_NODE   = "image_input:0"
OUTPUT_NODES = [
    "conv2d_93/BiasAdd:0",   # escala grande  (52x52)
    "conv2d_101/BiasAdd:0",  # escala mediana (26x26)
    "conv2d_109/BiasAdd:0",  # escala pequeña (13x13)
]

ANCHORS = np.array([
    [10,13],  [16,30],  [33,23],   # escala 52x52
    [30,61],  [62,45],  [59,119],  # escala 26x26
    [116,90], [156,198],[373,326], # escala 13x13
], dtype=np.float32)

ANCHOR_MASK = [[0,1,2], [3,4,5], [6,7,8]]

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

INPUT_SHAPE = (416, 416)
CONF_THRESH = 0.3
IOU_THRESH  = 0.45

# ── colores por clase ──────────────────────────────────────────────────────────
np.random.seed(42)
COLORS = (np.random.rand(NUM_CLASSES, 3) * 200 + 55).astype(int).tolist()


# ── preproceso ────────────────────────────────────────────────────────────────
def preprocess(image_path):
    """Carga imagen, la redimensiona con letterbox a 416x416 y normaliza."""
    if image_path.lower().endswith(".gif"):
        pil = Image.open(image_path)
        pil.seek(0)
        img_rgb = np.array(pil.convert("RGB"))
    else:
        bgr = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    orig_h, orig_w = img_rgb.shape[:2]
    scale = min(INPUT_SHAPE[0] / orig_h, INPUT_SHAPE[1] / orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)

    resized = cv2.resize(img_rgb, (new_w, new_h))
    padded = np.full((INPUT_SHAPE[0], INPUT_SHAPE[1], 3), 128, dtype=np.uint8)
    dh = (INPUT_SHAPE[0] - new_h) // 2
    dw = (INPUT_SHAPE[1] - new_w) // 2
    padded[dh:dh+new_h, dw:dw+new_w] = resized

    blob = padded.astype(np.float32) / 255.0
    blob = np.expand_dims(blob, 0)   # (1, 416, 416, 3)
    return blob, img_rgb, (orig_h, orig_w), (dh, dw, new_h, new_w)


# ── decode de una escala YOLO ─────────────────────────────────────────────────
def decode_predictions(feat, anchors, input_shape):
    """Convierte el tensor de salida crudo en boxes (cx,cy,w,h,conf,cls...)."""
    B, gH, gW, _ = feat.shape
    n_anch = len(anchors)

    feat = feat.reshape(B, gH, gW, n_anch, 5 + NUM_CLASSES)

    # activaciones
    box_xy   = 1 / (1 + np.exp(-feat[..., :2]))   # sigmoid
    box_wh   = feat[..., 2:4]
    box_conf = 1 / (1 + np.exp(-feat[..., 4:5]))  # sigmoid
    box_prob = 1 / (1 + np.exp(-feat[..., 5:]))   # sigmoid

    # grilla
    grid_y, grid_x = np.meshgrid(np.arange(gH), np.arange(gW), indexing="ij")
    grid_xy = np.stack([grid_x, grid_y], axis=-1).reshape(1, gH, gW, 1, 2).astype(np.float32)

    # coordenadas absolutas en píxeles de 416x416
    box_xy = (box_xy + grid_xy) / np.array([gW, gH], dtype=np.float32)
    box_wh = np.exp(box_wh) * anchors.reshape(1, 1, 1, n_anch, 2) / np.array(input_shape[::-1], dtype=np.float32)

    # (xmin, ymin, xmax, ymax) normalizados 0-1
    xmin = (box_xy[..., 0] - box_wh[..., 0] / 2)[..., np.newaxis]
    ymin = (box_xy[..., 1] - box_wh[..., 1] / 2)[..., np.newaxis]
    xmax = (box_xy[..., 0] + box_wh[..., 0] / 2)[..., np.newaxis]
    ymax = (box_xy[..., 1] + box_wh[..., 1] / 2)[..., np.newaxis]

    scores = box_conf * box_prob  # (1, gH, gW, n_anch, 80)

    boxes  = np.concatenate([xmin, ymin, xmax, ymax], axis=-1)
    return boxes.reshape(-1, 4), scores.reshape(-1, NUM_CLASSES)


# ── NMS ───────────────────────────────────────────────────────────────────────
def nms(all_boxes, all_scores, conf_thresh, iou_thresh):
    mask = all_scores.max(axis=1) > conf_thresh
    boxes  = all_boxes[mask]
    scores = all_scores[mask]
    if len(boxes) == 0:
        return []

    class_ids = scores.argmax(axis=1)
    confs = scores.max(axis=1)

    # cv2 NMSBoxes espera (x,y,w,h) en píxeles
    results = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        b = boxes[idx]
        c = confs[idx]
        # convertir a [x, y, w, h] (normalizados, cv2 los acepta)
        xywh = [[float(b[i,0]), float(b[i,1]),
                  float(b[i,2]-b[i,0]), float(b[i,3]-b[i,1])] for i in range(len(b))]
        keep = cv2.dnn.NMSBoxes(xywh, c.tolist(), conf_thresh, iou_thresh)
        if len(keep):
            for k in (keep.flatten() if isinstance(keep, np.ndarray) else keep):
                results.append({
                    "class_id": int(cls),
                    "class":    COCO_CLASSES[int(cls)],
                    "conf":     float(c[k]),
                    "box_norm": boxes[idx[k]].tolist(),  # [xmin,ymin,xmax,ymax] 0-1
                })
    return results


# ── dibujar detecciones ───────────────────────────────────────────────────────
def draw_detections(img_rgb, detections, orig_shape, pad_info):
    """Dibuja cajas y etiquetas sobre la imagen original."""
    img = img_rgb.copy()
    H, W = orig_shape
    dh, dw, new_h, new_w = pad_info

    for d in detections:
        xmin, ymin, xmax, ymax = d["box_norm"]
        # desnormalizar de espacio 416x416 → espacio recortado
        xmin = xmin * INPUT_SHAPE[1]
        ymin = ymin * INPUT_SHAPE[0]
        xmax = xmax * INPUT_SHAPE[1]
        ymax = ymax * INPUT_SHAPE[0]
        # quitar padding
        xmin = (xmin - dw) / new_w * W
        ymin = (ymin - dh) / new_h * H
        xmax = (xmax - dw) / new_w * W
        ymax = (ymax - dh) / new_h * H

        xmin, ymin = max(0, int(xmin)), max(0, int(ymin))
        xmax, ymax = min(W-1, int(xmax)), min(H-1, int(ymax))

        color = COLORS[d["class_id"]]
        label = f"{d['class']} {d['conf']:.2f}"
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (xmin, ymin-th-4), (xmin+tw+2, ymin), color, -1)
        cv2.putText(img, label, (xmin+1, ymin-3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    return img


# ── cargar y correr un .pb ────────────────────────────────────────────────────
def run_pb_inference(pb_path, blob):
    """
    Carga un frozen graph TF1 (.pb) y ejecuta inferencia.
    Devuelve las salidas crudas o None si falla.
    """
    graph = tf.compat.v1.Graph()
    with graph.as_default():
        graph_def = tf.compat.v1.GraphDef()
        with open(pb_path, "rb") as f:
            graph_def.ParseFromString(f.read())
        tf.import_graph_def(graph_def, name="")

    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True

    with tf.compat.v1.Session(graph=graph, config=config) as sess:
        in_t  = graph.get_tensor_by_name(INPUT_NODE)
        out_ts = [graph.get_tensor_by_name(n) for n in OUTPUT_NODES]
        outputs = sess.run(out_ts, feed_dict={in_t: blob})
    return outputs


# ── pipeline completo ─────────────────────────────────────────────────────────
def infer(pb_path, image_path, tag):
    print(f"\n{'='*60}")
    print(f"  Modelo : {os.path.basename(pb_path)}")
    print(f"  Imagen : {os.path.basename(image_path)}")
    print(f"{'='*60}")

    blob, orig_img, orig_shape, pad_info = preprocess(image_path)
    print(f"  Input blob shape: {blob.shape}  min={blob.min():.3f}  max={blob.max():.3f}")

    print("  Ejecutando inferencia...")
    try:
        outputs = run_pb_inference(pb_path, blob)
    except Exception as e:
        print(f"  !! ERROR al ejecutar el modelo: {e}")
        return

    print(f"  Output shapes: {[o.shape for o in outputs]}")

    all_boxes, all_scores = [], []
    for i, (feat, mask_idx) in enumerate(zip(outputs, ANCHOR_MASK)):
        anch = ANCHORS[mask_idx]
        boxes, scores = decode_predictions(feat, anch, INPUT_SHAPE)
        all_boxes.append(boxes)
        all_scores.append(scores)

    all_boxes  = np.vstack(all_boxes)
    all_scores = np.vstack(all_scores)

    detections = nms(all_boxes, all_scores, CONF_THRESH, IOU_THRESH)
    print(f"  Detecciones (conf>{CONF_THRESH}): {len(detections)}")
    for d in sorted(detections, key=lambda x: -x["conf"])[:15]:
        print(f"    [{d['class']:20s}] conf={d['conf']:.3f}  box={[f'{v:.3f}' for v in d['box_norm']]}")

    result_img = draw_detections(orig_img, detections, orig_shape, pad_info)
    out_path = os.path.join(OUT_DIR, f"result_{tag}.jpg")
    cv2.imwrite(out_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))
    print(f"  Imagen guardada: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else SAMPLE_GIF

    print("\n>>> MODELO FLOAT (FP32)")
    infer(FLOAT_PB, image_path, "float")

    print("\n>>> MODELO CUANTIZADO (Vitis-AI INT8)")
    print("="*60)
    print("  Intentando cargar quantize_eval_model.pb ...")
    try:
        infer(QUANT_PB, image_path, "quantized")
    except Exception as e:
        print(f"  !! No se puede ejecutar: {e}")
        print()
        print("  EXPLICACIÓN:")
        print("  ─────────────────────────────────────────────────────────")
        print("  El archivo 'quantize_eval_model.pb' usa operaciones")
        print("  propietarias de Vitis-AI (FixNeuron) que NO son parte")
        print("  de TensorFlow estándar. Para ejecutarlo necesitas:")
        print()
        print("  1. Vitis-AI Docker con vai_q_tensorflow instalado:")
        print("     xilinx/vitis-ai-tensorflow:latest")
        print()
        print("  2. Compilarlo a xmodel para hardware Xilinx (FPGA/VEK280)")
        print("     y ejecutarlo con el Vitis-AI Runtime (VART).")
        print()
        print("  En un PC estándar solo el modelo FLOAT puede ejecutarse.")
        print("  ─────────────────────────────────────────────────────────")
