"""
Convierte yolov4-leaky-416.pb (float32) a TFLite INT8 real.

Post-Training Quantization:
  - Pesos:       float32 → INT8  (sin imágenes, se hace directamente)
  - Activaciones: float32 → INT8  (necesita imágenes de calibración para
                                    medir rangos reales)
  - Cálculo:     INT8 × INT8 → INT32 (aritmética entera real en ARM NEON)

Inputs/Outputs del grafo (verificados inspeccionando el .pb):
  input:   'image_input'           shape (1, 416, 416, 3)  float32 [0..1]
  outputs: 'conv2d_93/BiasAdd'     shape (1, 52, 52, 255)
           'conv2d_101/BiasAdd'    shape (1, 26, 26, 255)
           'conv2d_109/BiasAdd'    shape (1, 13, 13, 255)
"""

import os
import sys
import numpy as np
import cv2
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

# ── rutas ──────────────────────────────────────────────────────────────────
MODEL_DIR = r"C:\project\vitis-ai\workspace\models\zoo\tf_yolov4-416_3.5\tf_yolov4-416_3.5"
PB_PATH   = os.path.join(MODEL_DIR, "float", "yolov4-leaky-416.pb")
OUT_PATH  = r"C:\project\vitis-ai\workspace\models\custom\yolov4_int8.tflite"
GIF_PATH  = os.path.join(MODEL_DIR, "code", "assets", "tracking.gif")

INPUT_SHAPE = (416, 416)

# ── preproceso (igual que en inferencia) ───────────────────────────────────
def letterbox(img_rgb):
    """Redimensiona con padding gris a 416x416, normaliza a [0,1] float32."""
    h, w = img_rgb.shape[:2]
    scale = min(INPUT_SHAPE[0] / h, INPUT_SHAPE[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h))
    padded = np.full((INPUT_SHAPE[0], INPUT_SHAPE[1], 3), 128, dtype=np.uint8)
    dh = (INPUT_SHAPE[0] - new_h) // 2
    dw = (INPUT_SHAPE[1] - new_w) // 2
    padded[dh:dh+new_h, dw:dw+new_w] = resized
    return padded.astype(np.float32) / 255.0  # [0..1]

# ── dataset de calibración ─────────────────────────────────────────────────
def load_calibration_images():
    """
    Extrae todos los frames del gif de muestra.
    Si tienes imágenes propias en una carpeta, cámbialas aquí.
    Cuantas más y más variadas, mejor calibración.
    """
    images = []

    # frames del gif incluido en el modelo
    gif = Image.open(GIF_PATH)
    try:
        while True:
            frame = np.array(gif.convert("RGB"))
            images.append(letterbox(frame))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass

    # si pasas una carpeta de imágenes como argumento, añádelas
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        calib_dir = sys.argv[1]
        for fname in sorted(os.listdir(calib_dir))[:200]:
            fpath = os.path.join(calib_dir, fname)
            bgr = cv2.imread(fpath)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                images.append(letterbox(rgb))

    print(f"  Imágenes de calibración: {len(images)}")
    return images


def representative_dataset_gen():
    """
    Generador que TFLite usa para medir rangos de activaciones.
    Cada yield devuelve un dict {nombre_tensor: array_float32}.
    El array debe tener el formato que el modelo original espera: float32 [0..1].
    """
    images = load_calibration_images()
    for img in images:
        yield [np.expand_dims(img, 0).astype(np.float32)]  # (1, 416, 416, 3)


# ── conversión ─────────────────────────────────────────────────────────────
def convert():
    print(f"\nFuente : {PB_PATH}")
    print(f"Destino: {OUT_PATH}\n")

    # Cargar el frozen graph TF1 usando la API de compatibilidad
    converter = tf.compat.v1.lite.TFLiteConverter.from_frozen_graph(
        graph_def_file=PB_PATH,
        input_arrays=["image_input"],
        output_arrays=[
            "conv2d_93/BiasAdd",
            "conv2d_101/BiasAdd",
            "conv2d_109/BiasAdd",
        ],
        input_shapes={"image_input": [1, 416, 416, 3]},
    )

    # ── configuración INT8 ─────────────────────────────────────────────────
    #
    # DEFAULT activa post-training quantization.
    # El converter cuantiza:
    #   - pesos:       automáticamente (no necesita datos)
    #   - activaciones: usando el representative_dataset para medir rangos
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen

    # Forzar que TODOS los ops sean INT8 (si alguno no soporta INT8
    # en TFLite, añadir tf.lite.OpsSet.TFLITE_BUILTINS como fallback)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
    ]

    # Tipo del tensor de entrada en tiempo de inferencia.
    # INT8: el ARM envía pixeles como int8 (-128..127), el modelo opera entero.
    # UINT8: alternativa más intuitiva (0..255), también entera.
    # Si se deja float32, la capa de entrada dequantiza → pierde parte del beneficio.
    converter.inference_input_type  = tf.uint8   # pixeles 0..255 directamente
    converter.inference_output_type = tf.float32 # salidas como float para postproceso fácil

    print("Calibrando y cuantizando (puede tardar 1-3 min)...")
    tflite_model = converter.convert()

    with open(OUT_PATH, "wb") as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / 1024 / 1024
    print(f"\n✓ Guardado: {OUT_PATH}")
    print(f"  Tamaño: {size_mb:.1f} MB")
    print(f"  (float32 original: ~245 MB → reducción ~{245/size_mb:.0f}x)")


# ── verificación rápida ────────────────────────────────────────────────────
def verify():
    print("\n── Verificando el modelo INT8 ──")
    interp = tf.lite.Interpreter(model_path=OUT_PATH)
    interp.allocate_tensors()

    inp  = interp.get_input_details()
    outs = interp.get_output_details()

    print(f"\n  Input:")
    for t in inp:
        print(f"    name={t['name']}  dtype={t['dtype'].__name__}  shape={t['shape']}")
        print(f"    quantization: scale={t['quantization'][0]:.6f}  zero_point={t['quantization'][1]}")

    print(f"\n  Outputs:")
    for t in outs:
        print(f"    name={t['name']}  dtype={t['dtype'].__name__}  shape={t['shape']}")

    # prueba rápida con imagen sintética
    print("\n  Prueba de inferencia con imagen aleatoria...")
    dummy = np.random.randint(0, 255, (1, 416, 416, 3), dtype=np.uint8)
    interp.set_tensor(inp[0]["index"], dummy)
    import time
    t0 = time.time()
    interp.invoke()
    t1 = time.time()

    for t in outs:
        out = interp.get_tensor(t["index"])
        print(f"    output shape={out.shape}  dtype={out.dtype}  min={out.min():.4f}  max={out.max():.4f}")

    print(f"\n  Tiempo de inferencia en CPU: {(t1-t0)*1000:.0f} ms  (en tu PC, no en ZedBoard)")
    print("\n  El modelo INT8 está listo para copiar a la ZedBoard.")
    print(f"  Comando: scp {OUT_PATH} root@<ip-zedboard>:/home/root/")


if __name__ == "__main__":
    convert()
    verify()
