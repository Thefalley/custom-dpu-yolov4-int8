#!/usr/bin/env python3
"""
Descarga todos los modelos YOLO del Vitis-AI Model Zoo (versión GPU float+quantized)
y los extrae en C:/project/vitis-ai/workspace/models/zoo/
"""

import os
import sys
import urllib.request
import zipfile
import tarfile

DEST_DIR = r"C:\project\vitis-ai\workspace\models\zoo"

YOLO_MODELS = [
    {
        "name": "pt_yolox-nano_3.5",
        "file": "pt_yolox-nano_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=pt_yolox-nano_3.5.zip",
    },
    {
        "name": "tf_yolov3_3.5",
        "file": "tf_yolov3_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=tf_yolov3_3.5.zip",
    },
    {
        "name": "tf_yolov4-416_3.5",
        "file": "tf_yolov4-416_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=tf_yolov4-416_3.5.zip",
    },
    {
        "name": "tf_yolov4-512_3.5",
        "file": "tf_yolov4-512_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=tf_yolov4-512_3.5.zip",
    },
    {
        "name": "tf2_yolov3_3.5",
        "file": "tf2_yolov3_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=tf2_yolov3_3.5.zip",
    },
    {
        "name": "pt_OFA-yolo_3.5",
        "file": "pt_OFA-yolo_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=pt_OFA-yolo_3.5.zip",
    },
    {
        "name": "pt_OFA-yolo_0.5_3.5",
        "file": "pt_OFA-yolo_0.5_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=pt_OFA-yolo_0.5_3.5.zip",
    },
    {
        "name": "pt_OFA-yolo_0.3_3.5",
        "file": "pt_OFA-yolo_0.3_3.5.zip",
        "url": "https://www.xilinx.com/bin/public/openDownload?filename=pt_OFA-yolo_0.3_3.5.zip",
    },
]


def progress_hook(count, block_size, total_size):
    if total_size > 0:
        pct = count * block_size * 100 // total_size
        pct = min(pct, 100)
        bar = "#" * (pct // 2)
        sys.stdout.write(f"\r  [{bar:<50}] {pct:3d}%")
        sys.stdout.flush()
        if pct == 100:
            print()
    else:
        downloaded = count * block_size
        sys.stdout.write(f"\r  Descargado: {downloaded // 1024} KB")
        sys.stdout.flush()


def download_and_extract(model):
    name = model["name"]
    url = model["url"]
    filename = model["file"]
    dest_path = os.path.join(DEST_DIR, filename)
    extract_dir = os.path.join(DEST_DIR, name)

    # Skip if already extracted
    if os.path.isdir(extract_dir):
        print(f"[SKIP] {name} ya existe en {extract_dir}")
        return

    print(f"\n[DESCARGANDO] {name}")
    print(f"  URL: {url}")

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=progress_hook)
    except Exception as e:
        print(f"  ERROR descargando: {e}")
        return

    print(f"  Extrayendo en {extract_dir} ...")
    os.makedirs(extract_dir, exist_ok=True)
    try:
        if filename.endswith(".zip"):
            with zipfile.ZipFile(dest_path, "r") as zf:
                zf.extractall(extract_dir)
        elif filename.endswith((".tar.gz", ".tgz")):
            with tarfile.open(dest_path, "r:gz") as tf:
                tf.extractall(extract_dir)
        print(f"  OK: {name}")
        # Remove zip after extraction
        os.remove(dest_path)
    except Exception as e:
        print(f"  ERROR extrayendo: {e}")


def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    print(f"Destino: {DEST_DIR}")
    print(f"Modelos YOLO a descargar: {len(YOLO_MODELS)}")

    for model in YOLO_MODELS:
        download_and_extract(model)

    print("\n=== COMPLETADO ===")
    print(f"Modelos en {DEST_DIR}:")
    for entry in sorted(os.listdir(DEST_DIR)):
        full = os.path.join(DEST_DIR, entry)
        if os.path.isdir(full):
            print(f"  [DIR] {entry}")
        else:
            print(f"  [FILE] {entry}")


if __name__ == "__main__":
    main()
