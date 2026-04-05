#!/usr/bin/env python3
"""
vis_activation.py — Visualiza el mapa de activaciones desde un fichero golden .txt

Lee cualquier *_activation.txt o weights.txt generado por generate_golden.py
y produce una imagen PNG con todos los canales como mapas de calor.

Formato soportado:
  - NCHW [1, C, H, W]  : activaciones estandar (QLinearConv, LeakyRelu, Add...)
  - NHWC [1, H, W, C]  : salidas post-Transpose (GraphOutput, layer_000-002)
  - OIHW [OC,IC,KH,KW] : pesos de QLinearConv (weights.txt)
  - 1D   [C]            : bias (bias.txt)

Uso:
  python vis_activation.py <fichero.txt>
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt --out fmap.png
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt --ch 3
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt --maxch 64
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt --colormap INFERNO
  python vis_activation.py golden/layer_005_QLinearConv/output_activation.txt --nhwc
"""

import os
import sys
import re
import argparse
import numpy as np
import cv2

# Colormaps disponibles en OpenCV
COLORMAPS = {
    "VIRIDIS":  cv2.COLORMAP_VIRIDIS,
    "INFERNO":  cv2.COLORMAP_INFERNO,
    "JET":      cv2.COLORMAP_JET,
    "HOT":      cv2.COLORMAP_HOT,
    "COOL":     cv2.COLORMAP_COOL,
    "MAGMA":    cv2.COLORMAP_MAGMA,
    "PLASMA":   cv2.COLORMAP_PLASMA,
    "TURBO":    cv2.COLORMAP_TURBO,
    "BONE":     cv2.COLORMAP_BONE,
}

DEFAULT_COLORMAP = "VIRIDIS"
DEFAULT_MAXCH    = 64
LABEL_H          = 28   # altura del pie de pagina


# ── parseo del fichero .txt ────────────────────────────────────────────────────
def parse_txt(path):
    """Devuelve (arr:ndarray, meta:dict) desde un fichero golden .txt."""
    with open(path, encoding="utf-8") as f:
        content = f.read()

    # Separar cabecera y datos en "---"
    if "---" not in content:
        raise ValueError(f"Formato invalido: no se encontro '---' en {path}")
    header_text, data_text = content.split("---\n", 1)

    # Parsear campos de la cabecera
    meta = {}
    for line in header_text.splitlines():
        line = line.strip()
        if line.startswith("shape:"):
            nums = re.findall(r"-?\d+", line.split(":", 1)[1])
            meta["shape"] = list(map(int, nums))
        elif line.startswith("dtype:"):
            meta["dtype"] = line.split(":", 1)[1].strip()
        elif line.startswith("numel:"):
            meta["numel"] = int(re.findall(r"\d+", line.split(":", 1)[1])[0])
        elif line.startswith("min:"):
            meta["min"] = float(line.split(":", 1)[1])
        elif line.startswith("max:"):
            meta["max"] = float(line.split(":", 1)[1])
        elif line.startswith("mean:"):
            meta["mean"] = float(line.split(":", 1)[1])
        elif line.startswith("std:"):
            meta["std"] = float(line.split(":", 1)[1])
        elif "===" in line:
            meta["title"] = line.replace("===", "").strip()

    if "shape" not in meta:
        raise ValueError("No se encontro 'shape' en la cabecera")

    dtype_np = np.dtype(meta.get("dtype", "float32"))
    # Parsear todos los tokens numericos del bloque de datos
    tokens = data_text.split()
    arr = np.array(tokens, dtype=dtype_np).reshape(meta["shape"])
    return arr, meta


# ── detectar layout (NCHW vs NHWC) ────────────────────────────────────────────
def detect_layout(shape):
    """
    Heuristica: si el ultimo dim es mucho mayor que el penultimo,
    probablemente es NHWC (C al final).
    Ej: [1, 52, 52, 255]  -> NHWC  (255 >> 52)
        [1, 32, 416, 416] -> NCHW  (32 <= 416)
    """
    if len(shape) != 4:
        return "NCHW"
    # NHWC: shape[-1] es el canal y es mayor que shape[-2] y shape[-3]
    if shape[-1] > shape[-2] and shape[-1] > shape[1]:
        return "NHWC"
    return "NCHW"


# ── extraer canales como array [C, H, W] ──────────────────────────────────────
def extract_channels(arr, layout):
    """Devuelve un array [C, H, W] float32 independientemente del layout."""
    a = arr.astype(np.float32)
    if a.ndim == 4:
        if layout == "NHWC":
            # [1, H, W, C] -> [C, H, W]
            a = a[0].transpose(2, 0, 1)
        else:
            # [1, C, H, W] -> [C, H, W]  (NCHW)
            a = a[0]
    elif a.ndim == 3:
        if layout == "NHWC":
            a = a.transpose(2, 0, 1)   # [H, W, C] -> [C, H, W]
        # else ya es [C, H, W]
    elif a.ndim == 2:
        a = a[np.newaxis, :, :]        # [H, W] -> [1, H, W]
    elif a.ndim == 1:
        # Bias u otro 1D: visualizar como "fila" de pixeles
        a = a[np.newaxis, np.newaxis, :]  # [1, 1, C]
    return a   # [C, H, W]


# ── calcular tamaño de celda optimo ───────────────────────────────────────────
def cell_size(H, W):
    """Devuelve el tamaño de celda en pixeles para el grid."""
    spatial = max(H, W)
    if spatial <= 13:  return 128   # upscale mapas muy pequeños
    if spatial <= 26:  return 104
    if spatial <= 52:  return 96
    if spatial <= 104: return 80
    if spatial <= 208: return 72
    return 64


# ── dibujar un canal como imagen coloreada ────────────────────────────────────
def render_channel(ch, cell_px, cmap_id, vmin=None, vmax=None):
    """Normaliza y colorea un canal [H, W] a una imagen BGR cell_px x cell_px."""
    mn = ch.min() if vmin is None else vmin
    mx = ch.max() if vmax is None else vmax
    if mx > mn:
        normed = (ch - mn) / (mx - mn)
    else:
        normed = np.zeros_like(ch)
    gray = (normed * 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cmap_id)
    return cv2.resize(colored, (cell_px, cell_px), interpolation=cv2.INTER_NEAREST)


# ── grid de todos los canales ─────────────────────────────────────────────────
def render_grid(channels, maxch, cell_px, cmap_id, meta, layout, path):
    """Genera el PNG con el grid de todos los canales."""
    C, H, W = channels.shape
    n_show = min(C, maxch)
    cols   = min(8, n_show)
    rows   = (n_show + cols - 1) // cols

    canvas_h = rows * cell_px + LABEL_H
    canvas_w = cols * cell_px
    canvas   = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for i in range(n_show):
        ch  = channels[i]
        img = render_channel(ch, cell_px, cmap_id)
        r, c = divmod(i, cols)
        y0, y1 = r * cell_px, (r + 1) * cell_px
        x0, x1 = c * cell_px, (c + 1) * cell_px
        canvas[y0:y1, x0:x1] = img

        # Etiqueta de canal (esquina superior izquierda de cada celda)
        label  = f"ch{i}"
        scale  = 0.30 if cell_px < 80 else 0.35
        cv2.putText(canvas, label, (x0 + 2, y0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

    # Barra de informacion inferior
    info = (f"{meta.get('title','')[:50]}  |  "
            f"shape={meta['shape']}  layout={layout}  dtype={meta['dtype']}  "
            f"min={meta['min']:.3f}  max={meta['max']:.3f}  "
            f"{n_show}/{C} canales")
    cv2.putText(canvas, info[:110], (4, canvas_h - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA)

    # Leyenda de escala (gradiente horizontal en la barra inferior)
    leg_w, leg_h = 120, 10
    leg_x, leg_y = canvas_w - leg_w - 4, canvas_h - LABEL_H + 4
    if leg_y > 0:
        gradient = np.tile(np.arange(leg_w, dtype=np.uint8), (leg_h, 1))
        legend   = cv2.applyColorMap(gradient, cmap_id)
        canvas[leg_y:leg_y + leg_h, leg_x:leg_x + leg_w] = legend
        cv2.putText(canvas, f"{meta['min']:.2f}", (leg_x, leg_y - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)
        cv2.putText(canvas, f"{meta['max']:.2f}", (leg_x + leg_w - 24, leg_y - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)

    cv2.imwrite(path, canvas)
    print(f"  Grid guardado: {path}")
    print(f"  Resolucion:    {canvas_w} x {canvas_h} px  ({n_show} canales, "
          f"{cols} cols x {rows} filas, {cell_px}px/celda)")


# ── canal unico a resolucion completa ─────────────────────────────────────────
def render_single_channel(channels, ch_idx, cmap_id, meta, layout, path):
    """Muestra un solo canal a su resolucion original (o upscaleada a minimo 256px)."""
    C, H, W = channels.shape
    if ch_idx >= C:
        print(f"ERROR: canal {ch_idx} fuera de rango (0-{C-1})")
        return

    ch    = channels[ch_idx]
    target = max(256, max(H, W))
    scale  = target / max(H, W)
    th, tw = int(H * scale), int(W * scale)

    img = render_channel(ch, 1, cmap_id)   # solo para normalizar
    # Re-renderizar a tamaño real
    mn, mx = ch.min(), ch.max()
    normed  = ((ch - mn) / (mx - mn) * 255).astype(np.uint8) if mx > mn else np.zeros_like(ch, np.uint8)
    colored = cv2.applyColorMap(normed, cmap_id)
    colored = cv2.resize(colored, (tw, th), interpolation=cv2.INTER_NEAREST)

    # Barra inferior con stats del canal
    bar    = np.zeros((LABEL_H, tw, 3), dtype=np.uint8)
    info   = (f"Canal {ch_idx}/{C-1}  |  "
              f"shape={meta['shape']}  layout={layout}  dtype={meta['dtype']}  "
              f"min={float(ch.min()):.3f}  max={float(ch.max()):.3f}  "
              f"mean={float(ch.mean()):.3f}  std={float(ch.std()):.3f}")
    cv2.putText(bar, info[:120], (4, LABEL_H - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA)
    out_img = np.vstack([colored, bar])
    cv2.imwrite(path, out_img)
    print(f"  Canal {ch_idx} guardado: {path}")
    print(f"  Resolucion: {tw} x {th} px  (original {W}x{H}, escala x{scale:.1f})")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Visualiza activaciones/pesos de golden .txt como mapa de calor")
    parser.add_argument("file",      help="Ruta al fichero *_activation.txt o weights.txt")
    parser.add_argument("--out",     default=None,  help="Fichero PNG de salida")
    parser.add_argument("--ch",      type=int, default=None, help="Mostrar solo canal N (full-res)")
    parser.add_argument("--maxch",   type=int, default=DEFAULT_MAXCH, help="Max canales en grid (default 64)")
    parser.add_argument("--colormap",default=DEFAULT_COLORMAP, choices=list(COLORMAPS.keys()),
                        help=f"Colormap (default {DEFAULT_COLORMAP})")
    parser.add_argument("--nhwc",    action="store_true", help="Forzar layout NHWC")
    parser.add_argument("--info",    action="store_true",
                        help="Solo mostrar metadatos del fichero, sin generar imagen")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"ERROR: no existe {args.file}")
        sys.exit(1)

    # ── leer fichero ──────────────────────────────────────────────────────────
    print(f"\nLeyendo: {args.file}")
    arr, meta = parse_txt(args.file)
    shape  = meta["shape"]
    dtype  = meta["dtype"]

    # ── --info: solo mostrar metadatos y salir ────────────────────────────────
    if args.info:
        print(f"\n{'='*55}")
        print(f"  METADATOS leidos del fichero")
        print(f"{'='*55}")
        print(f"  Titulo  : {meta.get('title', 'N/A')}")
        print(f"  shape   : {shape}          <- usado para reshape()")
        print(f"  dtype   : {dtype}         <- tipo de dato de cada valor")
        print(f"  numel   : {meta.get('numel', 'N/A')}   <- N*C*H*W total de valores")
        print(f"  min     : {meta.get('min', 'N/A')}")
        print(f"  max     : {meta.get('max', 'N/A')}")
        print(f"  mean    : {meta.get('mean', 'N/A')}")
        print(f"  std     : {meta.get('std', 'N/A')}")
        layout_auto = "NHWC" if args.nhwc else detect_layout(shape)
        print(f"  layout  : {layout_auto}       <- detectado automaticamente")
        channels = extract_channels(arr, layout_auto)
        C, H, W = channels.shape
        print(f"{'='*55}")
        print(f"  Array reconstruido:")
        print(f"    arr.shape  = {arr.shape}")
        print(f"    arr.dtype  = {arr.dtype}")
        print(f"    canales    = {C}")
        print(f"    espacial   = {W} x {H} px")
        print(f"    flat[0]    = {arr.flat[0]}  (primer valor del fichero)")
        print(f"    flat[-1]   = {arr.flat[-1]}  (ultimo valor del fichero)")
        idx_mid = arr.size // 2
        print(f"    flat[{idx_mid}] = {arr.flat[idx_mid]}  (valor central)")
        print(f"{'='*55}\n")
        return

    print(f"  shape={shape}  dtype={dtype}  "
          f"min={meta['min']:.3f}  max={meta['max']:.3f}  "
          f"mean={meta['mean']:.3f}  std={meta['std']:.3f}")

    # ── detectar layout ───────────────────────────────────────────────────────
    layout = "NHWC" if args.nhwc else detect_layout(shape)
    print(f"  Layout detectado: {layout}")

    # ── extraer canales [C, H, W] ─────────────────────────────────────────────
    channels = extract_channels(arr, layout)
    C, H, W  = channels.shape
    print(f"  Canales: {C}  Resolucion espacial: {W}x{H}")

    # ── nombre del fichero de salida ──────────────────────────────────────────
    base = os.path.splitext(args.file)[0]
    cmap_id = COLORMAPS[args.colormap]

    if args.ch is not None:
        # Un solo canal a full-res
        out_path = args.out or f"{base}_ch{args.ch:03d}.png"
        render_single_channel(channels, args.ch, cmap_id, meta, layout, out_path)
    else:
        # Grid de todos los canales
        cell_px  = cell_size(H, W)
        out_path = args.out or f"{base}_grid.png"
        render_grid(channels, args.maxch, cell_px, cmap_id, meta, layout, out_path)


if __name__ == "__main__":
    main()
