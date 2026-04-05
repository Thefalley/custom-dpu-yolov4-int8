"""
Convierte yolov4-leaky-416.pb → ONNX float → ONNX INT8
usando tf2onnx + onnxruntime quantization.

El ONNX INT8 resultante:
  - Pesos:       INT8
  - Activaciones: INT8 (calibradas con imágenes reales)
  - Computo:     int8 x int8 -> int32 (ONNX Runtime lo garantiza en ARM y x86)
"""

import os
import sys
import numpy as np
import cv2
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import tf2onnx
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
)

# ── rutas ──────────────────────────────────────────────────────────────────
MODEL_DIR   = r"C:\project\vitis-ai\workspace\models\zoo\tf_yolov4-416_3.5\tf_yolov4-416_3.5"
PB_PATH     = os.path.join(MODEL_DIR, "float", "yolov4-leaky-416.pb")
GIF_PATH    = os.path.join(MODEL_DIR, "code", "assets", "tracking.gif")
ONNX_FLOAT  = r"C:\project\vitis-ai\workspace\models\custom\yolov4_float.onnx"
ONNX_INT8   = r"C:\project\vitis-ai\workspace\models\custom\yolov4_int8.onnx"
INPUT_SHAPE = (416, 416)

# ── paso 1: .pb → ONNX float ───────────────────────────────────────────────
def pb_to_onnx():
    print("=== Paso 1: .pb -> ONNX float ===")

    graph_def = tf.compat.v1.GraphDef()
    with open(PB_PATH, "rb") as f:
        graph_def.ParseFromString(f.read())

    # Especificar inputs/outputs del grafo
    input_names  = ["image_input:0"]
    output_names = [
        "conv2d_93/BiasAdd:0",
        "conv2d_101/BiasAdd:0",
        "conv2d_109/BiasAdd:0",
    ]

    # tf2onnx convierte el frozen graph
    onnx_model, _ = tf2onnx.convert.from_graph_def(
        graph_def,
        input_names=input_names,
        output_names=output_names,
        shape_override={"image_input:0": [1, 416, 416, 3]},
        opset=13,
    )

    import onnx
    onnx.save(onnx_model, ONNX_FLOAT)
    size_mb = os.path.getsize(ONNX_FLOAT) / 1024 / 1024
    print(f"  Guardado: {ONNX_FLOAT}  ({size_mb:.1f} MB)")


# ── preproceso ─────────────────────────────────────────────────────────────
def letterbox(img_rgb):
    h, w = img_rgb.shape[:2]
    scale = min(INPUT_SHAPE[0] / h, INPUT_SHAPE[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h))
    padded = np.full((INPUT_SHAPE[0], INPUT_SHAPE[1], 3), 128, dtype=np.uint8)
    dh = (INPUT_SHAPE[0] - new_h) // 2
    dw = (INPUT_SHAPE[1] - new_w) // 2
    padded[dh:dh+new_h, dw:dw+new_w] = resized
    # ONNX float model espera float32 [0..1] con forma (1,416,416,3)
    blob = padded.astype(np.float32) / 255.0
    return np.expand_dims(blob, 0)


def load_calib_images():
    images = []
    gif = Image.open(GIF_PATH)
    try:
        while True:
            frame = np.array(gif.convert("RGB"))
            images.append(letterbox(frame))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        for fname in sorted(os.listdir(sys.argv[1]))[:200]:
            bgr = cv2.imread(os.path.join(sys.argv[1], fname))
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                images.append(letterbox(rgb))
    print(f"  Imagenes de calibracion: {len(images)}")
    return images


# ── calibration reader para onnxruntime ───────────────────────────────────
class YoloCalibReader(CalibrationDataReader):
    def __init__(self, images):
        self.images = images
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.images):
            return None
        # nombre del input en el ONNX = nombre original del nodo TF sin ':'
        data = {"image_input:0": self.images[self.idx]}
        self.idx += 1
        return data


# ── paso 2: ONNX float → ONNX INT8 ────────────────────────────────────────
def onnx_to_int8():
    print("\n=== Paso 2: ONNX float -> ONNX INT8 ===")
    images = load_calib_images()
    reader = YoloCalibReader(images)

    # QOperator: inserta operadores QLinearConv, QLinearMatMul, etc.
    # Estos operadores usan int8_t x int8_t -> int32_t internamente.
    # QDQ (alternativa) inserta QuantizeLinear/DequantizeLinear por capas.
    quantize_static(
        model_input=ONNX_FLOAT,
        model_output=ONNX_INT8,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,   # operadores INT8 reales
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )

    size_mb = os.path.getsize(ONNX_INT8) / 1024 / 1024
    print(f"  Guardado: {ONNX_INT8}  ({size_mb:.1f} MB)")


# ── verificacion rapida con onnxruntime ───────────────────────────────────
def verify_onnx_int8():
    print("\n=== Verificacion ONNX INT8 ===")
    import onnxruntime as ort
    import time

    sess = ort.InferenceSession(ONNX_INT8, providers=["CPUExecutionProvider"])

    inputs  = sess.get_inputs()
    outputs = sess.get_outputs()

    print("  Inputs:")
    for i in inputs:
        print(f"    {i.name}  shape={i.shape}  type={i.type}")

    print("  Outputs:")
    for o in outputs:
        print(f"    {o.name}  shape={o.shape}  type={o.type}")

    # prueba con imagen real (primer frame del gif)
    gif = Image.open(GIF_PATH)
    gif.seek(0)
    frame = np.array(gif.convert("RGB"))
    blob = letterbox(frame)

    out_names = [o.name for o in outputs]
    t0 = time.time()
    results = sess.run(out_names, {inputs[0].name: blob})
    t1 = time.time()

    print(f"\n  Tiempo inferencia (x86, 1 hilo): {(t1-t0)*1000:.0f} ms")
    for name, arr in zip(out_names, results):
        print(f"  {name}  shape={arr.shape}  dtype={arr.dtype}  min={arr.min():.4f}  max={arr.max():.4f}")

    print(f"\n  Float:  {os.path.getsize(ONNX_FLOAT)/1024/1024:.1f} MB")
    print(f"  INT8:   {os.path.getsize(ONNX_INT8)/1024/1024:.1f} MB")


if __name__ == "__main__":
    pb_to_onnx()
    onnx_to_int8()
    verify_onnx_int8()
