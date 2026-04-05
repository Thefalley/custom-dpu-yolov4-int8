#!/usr/bin/env python3
"""
explore_golden.py — Explorador global de activaciones y pesos

Edita el bloque CONFIGURACION y ejecuta el script.
Genera imagenes PNG para cada capa seleccionada y muestra stats en consola.

Uso:
  python explore_golden.py
"""

import os
import sys
import re
import cv2
import numpy as np

# ─── CONFIGURACION — editar estas variables ───────────────────────────────────

GOLDEN_DIR = r"C:\project\vitis-ai\workspace\results\golden"
OUT_DIR    = r"C:\project\vitis-ai\workspace\results\vis_output"

# Capas a visualizar — opciones:
#   [5, 7, 17]           → solo esas capas (por numero de indice)
#   "all"                → todas las 263 capas
#   "QLinearConv"        → todas las capas de ese tipo de op
#   "QLinearLeakyRelu"
#   "QLinearAdd"
#   "QLinearConcat"
#   ["QLinearConv", "QLinearAdd"]  → varios tipos a la vez
LAYERS = [5, 7, 17, 20, 247]

# Que ficheros visualizar por cada capa
VIS_INPUT    = True    # input_activation.txt
VIS_OUTPUT   = True    # output_activation.txt
VIS_WEIGHTS  = True    # weights.txt  (solo en QLinearConv)
VIS_COMPARE  = True    # imagen comparativa input vs output lado a lado
PRINT_PARAMS = True    # imprimir contenido de params.txt en consola

# Visualizacion
COLORMAP     = "VIRIDIS"   # VIRIDIS | INFERNO | JET | HOT | MAGMA | PLASMA | TURBO | BONE
MAX_CHANNELS = 64           # max canales en el grid de cada imagen
SINGLE_CHANNEL = None       # None = grid completo | numero entero = solo ese canal

# ─────────────────────────────────────────────────────────────────────────────

# Importar funciones de vis_activation.py (mismo directorio)
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPTS_DIR)
from vis_activation import (parse_txt, detect_layout, extract_channels,
                             render_grid, render_single_channel,
                             cell_size, COLORMAPS)

CMAP_ID = COLORMAPS.get(COLORMAP, cv2.COLORMAP_VIRIDIS)
LABEL_H = 28


# ── seleccion de capas ─────────────────────────────────────────────────────────
def select_layers(golden_dir, cfg):
    """
    Devuelve lista de (idx, op_type, folder_name) segun la configuracion LAYERS.
    """
    entries = []
    for name in sorted(os.listdir(golden_dir)):
        if not name.startswith("layer_"):
            continue
        full = os.path.join(golden_dir, name)
        if not os.path.isdir(full):
            continue
        parts = name.split("_", 2)        # ["layer", "005", "QLinearConv"]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[1])
        except ValueError:
            continue
        op_type = parts[2]
        entries.append((idx, op_type, name))

    if cfg == "all":
        return entries

    selected = []
    cfg_list = cfg if isinstance(cfg, list) else [cfg]

    for idx, op_type, name in entries:
        for item in cfg_list:
            if isinstance(item, int) and item == idx:
                selected.append((idx, op_type, name))
                break
            elif isinstance(item, str) and item == op_type:
                selected.append((idx, op_type, name))
                break

    return selected


# ── leer y mostrar params.txt ──────────────────────────────────────────────────
def print_params(layer_dir, layer_name):
    path = os.path.join(layer_dir, "params.txt")
    if not os.path.exists(path):
        return
    print(f"\n  {'-'*52}")
    print(f"  params.txt - {layer_name}")
    print(f"  {'-'*52}")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("==="):
                print(f"    {line}", end="")
    print()


# ── generar imagen comparativa input vs output ─────────────────────────────────
def render_compare(in_path, out_path, save_path, layer_name):
    """Genera un PNG con input (izquierda) y output (derecha) lado a lado."""
    if not os.path.exists(in_path) or not os.path.exists(out_path):
        return False

    in_arr,  in_meta  = parse_txt(in_path)
    out_arr, out_meta = parse_txt(out_path)

    in_layout  = detect_layout(in_meta["shape"])
    out_layout = detect_layout(out_meta["shape"])

    in_ch  = extract_channels(in_arr,  in_layout)
    out_ch = extract_channels(out_arr, out_layout)

    C_in,  H_in,  W_in  = in_ch.shape
    C_out, H_out, W_out = out_ch.shape

    n_in  = min(C_in,  MAX_CHANNELS)
    n_out = min(C_out, MAX_CHANNELS)

    cell_in  = cell_size(H_in,  W_in)
    cell_out = cell_size(H_out, W_out)
    cols = 8

    rows_in  = (n_in  + cols - 1) // cols
    rows_out = (n_out + cols - 1) // cols
    max_rows = max(rows_in, rows_out)

    def build_half(channels, n_show, cell_px, meta, layout):
        C, H, W = channels.shape
        c = min(8, n_show)
        r = (n_show + c - 1) // c
        canvas = np.zeros((max_rows * cell_px + LABEL_H, c * cell_px, 3), dtype=np.uint8)
        for i in range(n_show):
            ch  = channels[i].astype(np.float32)
            mn, mx = ch.min(), ch.max()
            normed = ((ch - mn) / (mx - mn) * 255).astype(np.uint8) if mx > mn else np.zeros_like(ch, np.uint8)
            colored = cv2.applyColorMap(normed, CMAP_ID)
            ri, ci = divmod(i, c)
            y0, y1 = ri * cell_px, (ri + 1) * cell_px
            x0, x1 = ci * cell_px, (ci + 1) * cell_px
            canvas[y0:y1, x0:x1] = cv2.resize(colored, (cell_px, cell_px), interpolation=cv2.INTER_NEAREST)
            cv2.putText(canvas, f"ch{i}", (x0 + 2, y0 + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
        info = (f"shape={meta['shape']} {layout}  "
                f"min={meta['min']:.2f} max={meta['max']:.2f}  {n_show}/{C} ch")
        cv2.putText(canvas, info[:80], (4, canvas.shape[0] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 200, 200), 1, cv2.LINE_AA)
        return canvas

    left  = build_half(in_ch,  n_in,  cell_in,  in_meta,  in_layout)
    right = build_half(out_ch, n_out, cell_out, out_meta, out_layout)

    # Ajustar alturas para que coincidan
    h_max = max(left.shape[0], right.shape[0])
    if left.shape[0] < h_max:
        pad = np.zeros((h_max - left.shape[0], left.shape[1], 3), dtype=np.uint8)
        left = np.vstack([left, pad])
    if right.shape[0] < h_max:
        pad = np.zeros((h_max - right.shape[0], right.shape[1], 3), dtype=np.uint8)
        right = np.vstack([right, pad])

    # Separador vertical
    sep = np.full((h_max, 6, 3), 60, dtype=np.uint8)
    combined = np.hstack([left, sep, right])

    # Barra de titulo
    title_bar = np.zeros((22, combined.shape[1], 3), dtype=np.uint8)
    cv2.putText(title_bar, f"INPUT", (4, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 200, 100), 1, cv2.LINE_AA)
    cv2.putText(title_bar, f"OUTPUT  —  {layer_name}",
                (left.shape[1] + 10, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 180, 255), 1, cv2.LINE_AA)

    final = np.vstack([title_bar, combined])
    cv2.imwrite(save_path, final)
    return True


# ── visualizacion de pesos [OC, IC, KH, KW] ───────────────────────────────────
def render_weight_grid(w, meta, save_path):
    """
    Muestra TODOS los OC filtros en un grid.

    Cada celda = un filtro de salida.  El color de la celda se calcula asi:
      - IC == 1  : el kernel KH×KW directamente
      - IC == 3  : los 3 canales como BGR (util en la primera capa sobre imagen RGB)
      - IC > 3   : magnitud L2 del kernel a lo largo del eje IC  →  [KH, KW]
                   representa "cuanto responde" ese filtro en media

    Resultado: OC celdas en grid de 8 columnas, cada celda KH×KW upscaleada.
    """
    OC, IC, KH, KW = w.shape
    n_show  = min(OC, MAX_CHANNELS)
    cols    = min(8, n_show)
    rows    = (n_show + cols - 1) // cols
    cell_px = max(96, min(192, 128))   # celdas grandes porque los kernels son pequeños

    canvas = np.zeros((rows * cell_px + LABEL_H, cols * cell_px, 3), dtype=np.uint8)

    for oc in range(n_show):
        kernel = w[oc].astype(np.float32)     # [IC, KH, KW]

        if IC == 1:
            ch2d = kernel[0]                  # [KH, KW]
            mn, mx = ch2d.min(), ch2d.max()
            g = ((ch2d - mn) / (mx - mn) * 255).astype(np.uint8) if mx > mn else np.zeros((KH, KW), np.uint8)
            cell_img = cv2.applyColorMap(g, CMAP_ID)

        elif IC == 3:
            # Tratar los 3 canales de entrada como BGR para la primera capa
            # (la imagen de entrada es RGB → índice 0=R, 1=G, 2=B en el modelo)
            # Normalizamos cada canal independientemente
            planes = []
            for c in range(3):
                p = kernel[c]
                mn, mx = p.min(), p.max()
                planes.append(((p - mn) / (mx - mn) * 255).astype(np.uint8) if mx > mn else np.zeros((KH, KW), np.uint8))
            # OpenCV usa BGR: mapeamos R=planes[0]→ch2, G=planes[1]→ch1, B=planes[2]→ch0
            cell_img = cv2.merge([planes[2], planes[1], planes[0]])

        else:
            # IC > 3: magnitud L2 a lo largo de IC  →  [KH, KW]
            mag = np.linalg.norm(kernel, axis=0)   # [KH, KW]
            mn, mx = mag.min(), mag.max()
            g = ((mag - mn) / (mx - mn) * 255).astype(np.uint8) if mx > mn else np.zeros((KH, KW), np.uint8)
            cell_img = cv2.applyColorMap(g, CMAP_ID)

        cell_img = cv2.resize(cell_img, (cell_px, cell_px), interpolation=cv2.INTER_NEAREST)

        r, c = divmod(oc, cols)
        y0, y1 = r * cell_px, (r + 1) * cell_px
        x0, x1 = c * cell_px, (c + 1) * cell_px
        canvas[y0:y1, x0:x1] = cell_img

        # Etiqueta del filtro
        cv2.putText(canvas, f"f{oc}", (x0 + 3, y0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

    # Barra de informacion
    mode = "RGB" if IC == 3 else ("L2-norm IC" if IC > 3 else "grayscale")
    info = (f"WEIGHTS  shape={list(w.shape)}  [OC,IC,KH,KW]  "
            f"color={mode}  {n_show}/{OC} filtros  "
            f"min={float(w.min()):.1f}  max={float(w.max()):.1f}")
    cv2.putText(canvas, info[:110], (4, canvas.shape[0] - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imwrite(save_path, canvas)
    return True


# ── visualizar un fichero de activacion ───────────────────────────────────────
def visualize_file(txt_path, save_path, label):
    """Lee txt_path, genera PNG en save_path. Devuelve True si OK."""
    if not os.path.exists(txt_path):
        return False
    try:
        arr, meta = parse_txt(txt_path)
        layout    = detect_layout(meta["shape"])
        channels  = extract_channels(arr, layout)
        C, H, W   = channels.shape
        cp        = cell_size(H, W)

        if SINGLE_CHANNEL is not None and SINGLE_CHANNEL < C:
            render_single_channel(channels, SINGLE_CHANNEL, CMAP_ID, meta, layout, save_path)
        else:
            render_grid(channels, MAX_CHANNELS, cp, CMAP_ID, meta, layout, save_path)
        return True
    except Exception as e:
        print(f"    ERROR en {label}: {e}")
        return False


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    layers = select_layers(GOLDEN_DIR, LAYERS)

    if not layers:
        print(f"ERROR: no se encontraron capas con LAYERS={LAYERS!r}")
        print(f"  Comprueba que GOLDEN_DIR existe: {GOLDEN_DIR}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  explore_golden.py — YOLOv4 INT8 Golden")
    print(f"  Capas seleccionadas : {len(layers)}")
    print(f"  Salida              : {OUT_DIR}")
    print(f"  Colormap            : {COLORMAP}  maxch={MAX_CHANNELS}")
    print(f"{'='*60}\n")

    summary = []   # (layer_name, archivos_generados, warnings)

    for idx, op_type, folder in layers:
        layer_dir  = os.path.join(GOLDEN_DIR, folder)
        layer_name = folder                         # "layer_005_QLinearConv"
        prefix     = os.path.join(OUT_DIR, folder)  # ruta base para PNGs

        print(f"[{idx:03d}] {op_type:<22}  {folder}")

        generated = []
        warnings  = []

        # ── params ────────────────────────────────────────────────────────────
        if PRINT_PARAMS:
            print_params(layer_dir, layer_name)

        # ── input_activation ──────────────────────────────────────────────────
        if VIS_INPUT:
            src = os.path.join(layer_dir, "input_activation.txt")
            dst = f"{prefix}_input.png"
            ok  = visualize_file(src, dst, "input")
            if ok:
                generated.append("input")
                # Stats rapidas
                arr, meta = parse_txt(src)
                print(f"    input  : shape={meta['shape']}  dtype={meta['dtype']}"
                      f"  [{meta['min']:.2f}, {meta['max']:.2f}]  -> {dst}")
            elif os.path.exists(src):
                warnings.append("input fallido")
            # else: archivo no existe (capa sin input separado)

        # ── output_activation ─────────────────────────────────────────────────
        if VIS_OUTPUT:
            src = os.path.join(layer_dir, "output_activation.txt")
            dst = f"{prefix}_output.png"
            ok  = visualize_file(src, dst, "output")
            if ok:
                generated.append("output")
                arr, meta = parse_txt(src)
                pct_sat = 0.0
                if meta["dtype"] == "int8":
                    flat = arr.flatten().astype(np.int32)
                    pct_sat = 100.0 * np.sum((flat == -128) | (flat == 127)) / flat.size
                sat_warn = f"  ** SATURACION {pct_sat:.1f}%" if pct_sat > 5 else ""
                print(f"    output : shape={meta['shape']}  dtype={meta['dtype']}"
                      f"  [{meta['min']:.2f}, {meta['max']:.2f}]{sat_warn}  -> {dst}")
                if pct_sat > 5:
                    warnings.append(f"saturacion {pct_sat:.1f}%")
            elif os.path.exists(src):
                warnings.append("output fallido")

        # ── weights ───────────────────────────────────────────────────────────
        if VIS_WEIGHTS and op_type == "QLinearConv":
            src = os.path.join(layer_dir, "weights.txt")
            dst = f"{prefix}_weights.png"
            if os.path.exists(src):
                try:
                    w_arr, w_meta = parse_txt(src)
                    # weights son [OC, IC, KH, KW] — usar renderizado especifico
                    if w_arr.ndim == 4:
                        render_weight_grid(w_arr, w_meta, dst)
                        generated.append("weights")
                        OC, IC, KH, KW = w_arr.shape
                        mode = "RGB" if IC == 3 else f"L2-norm {IC}ch"
                        print(f"    weights: [OC={OC}, IC={IC}, KH={KH}, KW={KW}]  "
                              f"color={mode}  [{w_meta['min']:.1f}, {w_meta['max']:.1f}]"
                              f"  -> {dst}")
                    else:
                        visualize_file(src, dst, "weights")
                        generated.append("weights")
                except Exception as e:
                    print(f"    ERROR weights: {e}")

        # ── comparativa input vs output ────────────────────────────────────────
        if VIS_COMPARE:
            in_src  = os.path.join(layer_dir, "input_activation.txt")
            out_src = os.path.join(layer_dir, "output_activation.txt")
            dst     = f"{prefix}_compare.png"
            if render_compare(in_src, out_src, dst, layer_name):
                generated.append("compare")
                print(f"    compare: input vs output lado a lado  -> {dst}")

        summary.append((layer_name, generated, warnings))
        print()

    # ── tabla resumen ──────────────────────────────────────────────────────────
    total_imgs = sum(len(g) for _, g, _ in summary)
    print(f"\n{'='*60}")
    print(f"  RESUMEN — {len(summary)} capas procesadas, {total_imgs} imagenes")
    print(f"{'='*60}")
    print(f"  {'Capa':<35} {'Generado':<30} {'Avisos'}")
    print(f"  {'-'*35} {'-'*30} {'-'*20}")
    for name, gen, warn in summary:
        gen_str  = " + ".join(gen) if gen else "nada"
        warn_str = ", ".join(warn) if warn else ""
        print(f"  {name:<35} {gen_str:<30} {warn_str}")
    print(f"\n  Salida: {OUT_DIR}\n")


if __name__ == "__main__":
    main()
