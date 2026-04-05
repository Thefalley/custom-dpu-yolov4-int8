#!/usr/bin/env python3
"""
layer_inspector.py — Consulta interactiva de tensores de capas

Carga layer_tensors.npz y pipeline_stats.json generados por dump_layer_outputs.py
y permite inspeccionar cualquier capa por indice, nombre de op o nombre del tensor.

Uso:
  python layer_inspector.py                    # lista todas las capas
  python layer_inspector.py 7                  # capa numero 7
  python layer_inspector.py 5 10 15           # capas 5, 10 y 15
  python layer_inspector.py --op QLinearConv   # todas las capas de ese tipo
  python layer_inspector.py --op MaxPool
  python layer_inspector.py --sat 5            # capas con saturacion > 5%
  python layer_inspector.py --shape 13         # capas cuya resolucion espacial es 13
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2

NPZ_PATH   = r"C:\project\vitis-ai\workspace\results\layer_outputs\layer_tensors.npz"
STATS_PATH = r"C:\project\vitis-ai\workspace\results\layer_outputs\pipeline_stats.json"
FMAP_DIR   = r"C:\project\vitis-ai\workspace\results\layer_outputs\feature_maps"
OUT_DIR    = r"C:\project\vitis-ai\workspace\results\layer_outputs"

MAX_CHANNELS_VIS = 32
GRID_CELL_PX     = 64


# ── carga de datos ─────────────────────────────────────────────────────────────
def load_data():
    if not os.path.exists(NPZ_PATH):
        print(f"ERROR: no existe {NPZ_PATH}")
        print("Ejecuta primero: python dump_layer_outputs.py")
        sys.exit(1)
    npz   = np.load(NPZ_PATH, allow_pickle=False)
    stats = json.load(open(STATS_PATH, encoding="utf-8"))
    # Construir indice: numero de capa -> (key_npz, stats_dict)
    index = {}
    for i, s in enumerate(stats):
        key = f"layer_{i:03d}_{s['op_type']}"
        index[i] = {"key": key, "stats": s, "available": key in npz.files}
    return npz, stats, index


# ── imprimir info de una capa ──────────────────────────────────────────────────
def print_layer(i, s, tensor=None):
    print(f"\n{'-'*60}")
    print(f"  Capa     : {i}")
    print(f"  Op       : {s['op_type']}")
    print(f"  Tensor   : {s['name'][:70]}")
    print(f"  Shape    : {s['shape']}")
    print(f"  Dtype    : {s['dtype']}")
    print(f"  Min/Max  : {s['min']:.4f} / {s['max']:.4f}")
    print(f"  Mean/Std : {s['mean']:.4f} / {s['std']:.4f}")
    print(f"  Numel    : {s['numel']:,}")
    if s['dtype'] == 'int8':
        print(f"  Sat neg  : {s.get('pct_sat_neg', 0):.2f}%  (valores == -128)")
        print(f"  Sat pos  : {s.get('pct_sat_pos', 0):.2f}%  (valores == +127)")
        print(f"  Ceros    : {s.get('pct_zero', 0):.2f}%")
    if tensor is not None:
        print(f"  Array    : {tensor.shape}  dtype={tensor.dtype}")
        flat = tensor.flatten().astype(np.float32)
        p25, p50, p75 = np.percentile(flat, [25, 50, 75])
        print(f"  p25/p50/p75: {p25:.3f} / {p50:.3f} / {p75:.3f}")


# ── guardar feature map de un tensor ──────────────────────────────────────────
def save_single_fmap(tensor, layer_idx, op_type, out_path):
    arr = tensor.squeeze(0).astype(np.float32)

    if arr.ndim == 3:
        if arr.shape[0] <= arr.shape[-1]:
            arr = arr.transpose(1, 2, 0)
    elif arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)[:, :, np.newaxis]

    if arr.ndim != 3:
        print(f"  (forma no visualizable: {tensor.shape})")
        return

    H, W, C = arr.shape
    n_show = min(C, MAX_CHANNELS_VIS)
    cols   = min(n_show, 8)
    rows   = (n_show + cols - 1) // cols
    cell_h = min(GRID_CELL_PX * 3, max(GRID_CELL_PX, H))
    cell_w = min(GRID_CELL_PX * 3, max(GRID_CELL_PX, W))

    canvas = np.zeros((rows * cell_h + 24, cols * cell_w, 3), dtype=np.uint8)
    for i in range(n_show):
        ch = arr[:, :, i]
        mn, mx = ch.min(), ch.max()
        ch_norm = (ch - mn) / (mx - mn) if mx > mn else np.zeros_like(ch)
        ch_color = cv2.applyColorMap((ch_norm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        ch_resized = cv2.resize(ch_color, (cell_w, cell_h))
        r, c = divmod(i, cols)
        canvas[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = ch_resized
        cv2.putText(canvas, f"ch{i}", (c * cell_w + 2, r * cell_h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

    info = f"[{layer_idx}] {op_type}  shape={tensor.shape}  {n_show}/{C} canales"
    cv2.putText(canvas, info[:90], (2, canvas.shape[0] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    cv2.imwrite(out_path, canvas)
    print(f"  Feature map: {out_path}")


# ── tabla de todas las capas ───────────────────────────────────────────────────
def print_all(stats):
    hdr = f"{'#':<4} {'Op':<22} {'Shape':<26} {'Dtype':<8} {'Min':>8} {'Max':>8} {'Mean':>8} {'sat-':>7} {'sat+':>7}"
    print(hdr)
    print("-" * len(hdr))
    for i, s in enumerate(stats):
        sat_n = s.get('pct_sat_neg', 0)
        sat_p = s.get('pct_sat_pos', 0)
        flag  = " <SAT>" if (sat_n > 5 or sat_p > 5) else ""
        print(f"{i:<4} {s['op_type']:<22} {str(s['shape']):<26} {s['dtype']:<8} "
              f"{s['min']:>8.2f} {s['max']:>8.2f} {s['mean']:>8.2f} "
              f"{sat_n:>6.1f}% {sat_p:>6.1f}%{flag}")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Inspecciona capas del pipeline YOLOv4 INT8")
    parser.add_argument("layers", nargs="*", help="Indices de capas (ej: 5 7 12)")
    parser.add_argument("--op",    type=str, help="Filtrar por tipo de op (ej: QLinearConv)")
    parser.add_argument("--sat",   type=float, help="Mostrar capas con saturacion > N%%")
    parser.add_argument("--shape", type=int,   help="Mostrar capas con dimension espacial == N")
    parser.add_argument("--save",  action="store_true", help="Guardar feature maps en layer_outputs/")
    args = parser.parse_args()

    npz, stats, index = load_data()

    # ── sin argumentos: mostrar tabla completa ─────────────────────────────────
    if not args.layers and not args.op and not args.sat and not args.shape:
        print_all(stats)
        print(f"\nTotal: {len(stats)} capas.  Usa un indice para inspeccionar una concreta.")
        print("  python layer_inspector.py 7")
        print("  python layer_inspector.py --op QLinearConv --save")
        return

    # ── seleccionar capas segun criterio ───────────────────────────────────────
    selected = []

    if args.layers:
        for tok in args.layers:
            try:
                selected.append(int(tok))
            except ValueError:
                print(f"AVISO: '{tok}' no es un entero, ignorado")

    if args.op:
        selected += [i for i, s in enumerate(stats) if s['op_type'] == args.op]

    if args.sat is not None:
        selected += [
            i for i, s in enumerate(stats)
            if s.get('pct_sat_neg', 0) > args.sat or s.get('pct_sat_pos', 0) > args.sat
        ]

    if args.shape is not None:
        selected += [
            i for i, s in enumerate(stats)
            if args.shape in s['shape']
        ]

    selected = sorted(set(selected))

    if not selected:
        print("No se encontraron capas con ese criterio.")
        return

    # ── mostrar cada capa seleccionada ─────────────────────────────────────────
    for i in selected:
        if i not in index:
            print(f"  Capa {i}: indice fuera de rango (0-{len(stats)-1})")
            continue

        entry  = index[i]
        s      = entry["stats"]
        tensor = None

        if entry["available"]:
            tensor = npz[entry["key"]]
        else:
            print(f"  Capa {i}: tensor no disponible en el npz")

        print_layer(i, s, tensor)

        if args.save and tensor is not None:
            safe = s['name'].replace("/","_").replace(":","_")[:50]
            out_path = os.path.join(OUT_DIR, f"inspect_{i:03d}_{s['op_type']}_{safe}.png")
            save_single_fmap(tensor, i, s['op_type'], out_path)

    print()


if __name__ == "__main__":
    main()
