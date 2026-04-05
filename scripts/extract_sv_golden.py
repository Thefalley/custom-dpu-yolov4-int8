#!/usr/bin/env python3
"""
extract_sv_golden.py — Genera ficheros .mem para testbenches SystemVerilog.

Lee los golden de numpy_ref.py y escribe ficheros hex compatibles con
$readmemh de SystemVerilog. Cada linea es un valor en hexadecimal.

Para layer_005 (QLinearConv) genera:
  - input_act.mem    int8  [1,3,416,416]  hex 2 digitos (complemento a 2)
  - weights.mem      int8  [32,3,3,3]     hex 2 digitos
  - bias.mem         int32 [32]           hex 8 digitos
  - output_act.mem   int8  [1,32,416,416] hex 2 digitos
  - pixel_000_acc.mem  int32 acumuladores de 32 filtros para pixel (0,0,0)
  - params.mem       parametros clave en hex

Tambien genera un header .svh con constantes.

Uso:
  python extract_sv_golden.py
"""

import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from numpy_ref import (read_tensor, parse_params, compute_multiplier_shift,
                       GOLDEN_DIR)

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'tb', 'golden_mem')
os.makedirs(OUT_DIR, exist_ok=True)


def int8_to_hex(val):
    """int8 (-128..127) a hex de 2 digitos (complemento a 2)."""
    return f"{val & 0xFF:02x}"


def int32_to_hex(val):
    """int32 a hex de 8 digitos (complemento a 2)."""
    return f"{val & 0xFFFFFFFF:08x}"


def int64_to_hex(val):
    """int64 a hex de 16 digitos."""
    return f"{val & 0xFFFFFFFFFFFFFFFF:016x}"


def write_mem(filename, values, fmt_func):
    """Escribe un fichero .mem con un valor hex por linea."""
    path = os.path.join(OUT_DIR, filename)
    with open(path, 'w') as f:
        for v in values:
            f.write(fmt_func(int(v)) + '\n')
    print(f"  {filename:30s}  {len(values):>10,} valores")
    return path


def extract_layer_005():
    """Extrae todos los datos de la capa 005 para testbenches."""
    print("=== Extrayendo golden de layer_005 (QLinearConv) ===")
    print()

    d = os.path.join(GOLDEN_DIR, 'layer_005_QLinearConv')
    p = parse_params(os.path.join(d, 'params.txt'))

    x = read_tensor(os.path.join(d, 'input_activation.txt'))
    w = read_tensor(os.path.join(d, 'weights.txt'))
    bias = read_tensor(os.path.join(d, 'bias.txt'))
    golden = read_tensor(os.path.join(d, 'output_activation.txt'))

    x_zp = int(p['x_zero_point'])
    w_zp = int(p['w_zero_point'])
    y_zp = int(p['y_zero_point'])
    M_float = p['x_scale'] * p['w_scale'] / p['y_scale']
    M0, n_shift, _ = compute_multiplier_shift(M_float)

    # ── Ficheros .mem ──

    # Activacion de entrada: int8 plano NCHW
    write_mem('layer005_input.mem', x.flatten(), int8_to_hex)

    # Pesos: int8 plano OIHW
    write_mem('layer005_weights.mem', w.flatten(), int8_to_hex)

    # Bias: int32 plano
    write_mem('layer005_bias.mem', bias.flatten(), int32_to_hex)

    # Salida esperada: int8 plano NCHW
    write_mem('layer005_output.mem', golden.flatten(), int8_to_hex)

    # ── Acumuladores para pixel (0,0,0,0) — para debug ──
    # Calcular los acumuladores int32 de los 32 filtros para el pixel (0,0)
    x_pad = np.pad(x.astype(np.int32),
                   ((0, 0), (0, 0), (1, 1), (1, 1)),
                   constant_values=x_zp)
    x_sh = x_pad - x_zp
    w_sh = w.astype(np.int32) - w_zp

    # Pixel (oh=0, ow=0): ventana 3x3 empieza en (0,0) del padded
    acc = np.zeros(32, dtype=np.int32)
    for oc in range(32):
        for kh in range(3):
            for kw in range(3):
                for ic in range(3):
                    acc[oc] += int(x_sh[0, ic, kh, kw]) * int(w_sh[oc, ic, kh, kw])
        acc[oc] += int(bias[oc])

    write_mem('layer005_pixel00_acc.mem', acc, int32_to_hex)

    # Salida esperada del pixel (0,0): 32 valores int8
    pixel_out = golden[0, :, 0, 0]  # 32 valores
    write_mem('layer005_pixel00_out.mem', pixel_out, int8_to_hex)

    # ── Primeras filas para test rapido ──
    # Solo la primera fila de salida (416 pixels × 32 canales)
    first_row = golden[0, :, 0, :]  # [32, 416]
    write_mem('layer005_row0_output.mem', first_row.flatten(), int8_to_hex)

    # ── Header SystemVerilog con parametros ──
    svh_path = os.path.join(OUT_DIR, 'layer005_params.svh')
    with open(svh_path, 'w') as f:
        f.write("// Parametros de layer_005 QLinearConv\n")
        f.write("// Generado por extract_sv_golden.py\n\n")
        f.write(f"localparam int C_IN      = 3;\n")
        f.write(f"localparam int C_OUT     = 32;\n")
        f.write(f"localparam int H_IN      = 416;\n")
        f.write(f"localparam int W_IN      = 416;\n")
        f.write(f"localparam int H_OUT     = 416;\n")
        f.write(f"localparam int W_OUT     = 416;\n")
        f.write(f"localparam int KH        = 3;\n")
        f.write(f"localparam int KW        = 3;\n")
        f.write(f"localparam int STRIDE    = 1;\n")
        f.write(f"localparam int PAD       = 1;\n")
        f.write(f"\n")
        f.write(f"localparam int signed X_ZP  = {x_zp};  // 8'h{x_zp & 0xFF:02x}\n")
        f.write(f"localparam int signed W_ZP  = {w_zp};  // 8'h{w_zp & 0xFF:02x}\n")
        f.write(f"localparam int signed Y_ZP  = {y_zp};  // 8'h{y_zp & 0xFF:02x}\n")
        f.write(f"\n")
        f.write(f"localparam int unsigned M0      = 32'h{M0 & 0xFFFFFFFF:08x};  // {M0}\n")
        f.write(f"localparam int unsigned N_SHIFT  = {n_shift};\n")
        f.write(f"\n")
        f.write(f"// Verificacion: M0/2^N_SHIFT = {M0 / 2**n_shift:.10f}\n")
        f.write(f"// Escala real:                 {M_float:.10f}\n")
        f.write(f"// Error:                       {abs(M0/2**n_shift - M_float)/M_float*1e6:.2f} ppm\n")
        f.write(f"\n")
        f.write(f"// Tamanos de tensores\n")
        f.write(f"localparam int N_INPUT   = {x.size};   // {x.nbytes} bytes\n")
        f.write(f"localparam int N_WEIGHTS = {w.size};   // {w.nbytes} bytes\n")
        f.write(f"localparam int N_BIAS    = {bias.size};     // {bias.nbytes} bytes\n")
        f.write(f"localparam int N_OUTPUT  = {golden.size};   // {golden.nbytes} bytes\n")
    print(f"  {'layer005_params.svh':30s}  parametros SystemVerilog")

    # ── Verificar que podemos reconstruir desde los .mem ──
    print()
    print("Verificacion: leer .mem y recalcular pixel (0,0)...")
    # Leer el .mem del pixel00_acc
    with open(os.path.join(OUT_DIR, 'layer005_pixel00_acc.mem')) as f:
        acc_read = [int(line.strip(), 16) for line in f if line.strip()]
    # Convertir de unsigned a signed
    acc_signed = [v if v < 0x80000000 else v - 0x100000000 for v in acc_read]
    print(f"  acc[0] del .mem = {acc_signed[0]}  (esperado: {int(acc[0])})")
    print(f"  Coincide: {acc_signed[0] == int(acc[0])}")

    print()
    print(f"Ficheros generados en: {OUT_DIR}")


def extract_layer_006():
    """Extrae golden de capa 006 (LeakyRelu) para testbenches."""
    print()
    print("=== Extrayendo golden de layer_006 (QLinearLeakyRelu) ===")
    print()

    d = os.path.join(GOLDEN_DIR, 'layer_006_QLinearLeakyRelu')
    p = parse_params(os.path.join(d, 'params.txt'))

    x = read_tensor(os.path.join(d, 'input_activation.txt'))
    golden = read_tensor(os.path.join(d, 'output_activation.txt'))

    x_zp = int(p['x_zero_point'])
    y_zp = int(p['y_zero_point'])
    alpha = p['alpha']
    M_pos = p['x_scale'] / p['y_scale']
    M_neg = alpha * p['x_scale'] / p['y_scale']
    M0_pos, n_pos, _ = compute_multiplier_shift(M_pos)
    M0_neg, n_neg, _ = compute_multiplier_shift(M_neg)

    # Solo primeros 1024 valores (para test rapido)
    write_mem('layer006_input_1k.mem', x.flatten()[:1024], int8_to_hex)
    write_mem('layer006_output_1k.mem', golden.flatten()[:1024], int8_to_hex)

    svh_path = os.path.join(OUT_DIR, 'layer006_params.svh')
    with open(svh_path, 'w') as f:
        f.write("// Parametros de layer_006 QLinearLeakyRelu\n\n")
        f.write(f"localparam int signed  X_ZP_LR    = {x_zp};\n")
        f.write(f"localparam int signed  Y_ZP_LR    = {y_zp};\n")
        f.write(f"localparam int unsigned M0_POS     = 32'h{M0_pos & 0xFFFFFFFF:08x};\n")
        f.write(f"localparam int unsigned N_POS      = {n_pos};\n")
        f.write(f"localparam int unsigned M0_NEG     = 32'h{M0_neg & 0xFFFFFFFF:08x};\n")
        f.write(f"localparam int unsigned N_NEG      = {n_neg};\n")
    print(f"  {'layer006_params.svh':30s}  parametros LeakyRelu")


if __name__ == '__main__':
    extract_layer_005()
    extract_layer_006()
    print()
    print("LISTO. Ficheros .mem preparados para $readmemh en SystemVerilog.")
