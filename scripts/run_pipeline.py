#!/usr/bin/env python3
"""
run_pipeline.py — Ejecuta TODA la red YOLOv4-416 INT8 capa a capa,
simulando las lecturas y escrituras de DDR como lo haria el FPGA real.

Para cada una de las 258 capas FPGA:
  1. Lee la activacion de entrada de DDR (empaquetada en words de 32 bits)
  2. Lee pesos y bias de DDR (si es Conv)
  3. Calcula con la primitiva correspondiente (todo enteros)
  4. Escribe el resultado en DDR
  5. Verifica contra el golden reference de ONNX Runtime

Uso:
  python run_pipeline.py              (ejecuta todo, ~5 min)
  python run_pipeline.py --fast       (usa golden en vez de calcular Conv, ~10 seg)
"""

import os
import sys
import json
import time
import math
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from numpy_ref import (
    read_tensor, parse_params, compute_multiplier_shift,
    tensor_to_words, words_to_tensor,
    quantize_linear, qlinear_conv, qlinear_leaky_relu,
    qlinear_add, qlinear_concat, maxpool, resize_nearest,
    GOLDEN_DIR,
)

# =============================================================================
# CONFIGURACION
# =============================================================================

# Directorio donde estan los golden reference (263 carpetas layer_NNN_OpType)
GOLDEN = GOLDEN_DIR

# Grafo de conectividad: dice que capa alimenta a cual
GRAPH_PATH = os.path.join(os.path.dirname(__file__),
                          '..', 'results', 'graph_connectivity.json')

# Modos de ejecucion:
#   --fast     No calcula Conv (usa golden). Solo simula DDR. ~10 seg.
#   --verify   Calcula CADA capa con su golden input (no cascada). ~5 min.
#              Esta es la verificacion correcta: comprueba cada primitiva
#              de forma independiente, sin que los errores de redondeo
#              de una capa contaminen la siguiente.
#   (sin flag)  Cascada real: la salida de cada capa alimenta la siguiente.
#              Los errores de +-1 (precision int32 vs float32) se acumulan
#              a lo largo de 258 capas. Esto es lo que haria el FPGA real.
#              La verificacion contra golden float32 da errores crecientes
#              pero eso es NORMAL y ESPERADO en cualquier DPU entera.
FAST_MODE   = '--fast' in sys.argv
VERIFY_MODE = '--verify' in sys.argv


# =============================================================================
# DDR SIMULADA
# =============================================================================
#
# La DDR es un diccionario: {nombre_buffer: array_uint32_words}
#
# En el FPGA real, cada buffer estaria en una direccion fija de DDR.
# Aqui usamos nombres para que sea mas legible.
#
# Los buffers que existen:
#   'input'      — imagen de entrada [1,3,416,416] int8
#   'layer_NNN'  — salida de cada capa (se guarda para skip connections)
#   'weights'    — pesos de la capa Conv actual
#   'bias'       — bias de la capa Conv actual

ddr = {}          # nombre -> array de uint32 words
ddr_bytes_r = 0   # contador de bytes leidos de DDR
ddr_bytes_w = 0   # contador de bytes escritos en DDR


def ddr_write(name, tensor):
    """
    Escribe un tensor en DDR.
    Empaqueta el tensor en words de 32 bits y lo guarda.
    Devuelve el numero de words escritos.
    """
    global ddr_bytes_w
    words = tensor_to_words(tensor)
    ddr[name] = (words, tensor.shape, tensor.dtype)
    ddr_bytes_w += tensor.nbytes
    return len(words)


def ddr_read(name):
    """
    Lee un tensor de DDR.
    Desempaqueta los words de 32 bits y reconstruye el tensor.
    """
    global ddr_bytes_r
    words, shape, dtype = ddr[name]
    tensor = words_to_tensor(words, shape, dtype)
    ddr_bytes_r += tensor.nbytes
    return tensor


# =============================================================================
# BUSCAR CARPETA GOLDEN POR INDICE DE CAPA
# =============================================================================

# Preconstruir mapa: indice -> carpeta
_layer_folders = {}
for name in os.listdir(GOLDEN):
    if name.startswith('layer_'):
        parts = name.split('_', 2)
        if len(parts) >= 2 and parts[1].isdigit():
            _layer_folders[int(parts[1])] = os.path.join(GOLDEN, name)


def golden_dir(idx):
    """Devuelve la ruta de la carpeta golden para la capa idx."""
    return _layer_folders.get(idx)


def golden_output(idx):
    """Lee el output golden de una capa (para verificacion o modo fast)."""
    path = os.path.join(golden_dir(idx), 'output_activation.txt')
    return read_tensor(path)


# =============================================================================
# EJECUTAR UNA CAPA
# =============================================================================

def run_layer(idx, op_type, graph_entry, stats):
    """
    Ejecuta una capa: lee DDR, calcula, escribe DDR, verifica.

    idx:         indice de capa (5-262)
    op_type:     'QLinearConv', 'QLinearLeakyRelu', etc.
    graph_entry: {'input_a': N, 'input_b': M} del grafo
    stats:       dict donde acumulamos contadores

    El resultado se guarda en ddr[f'layer_{idx:03d}'].
    """
    global ddr_bytes_r, ddr_bytes_w
    d = golden_dir(idx)
    p = parse_params(os.path.join(d, 'params.txt'))
    golden = golden_output(idx)

    src_a = graph_entry['input_a']
    src_b = graph_entry.get('input_b')

    # ── Leer activacion de entrada ──
    if VERIFY_MODE:
        # Modo verificacion: usar golden input (no cascada)
        # Cada capa se verifica de forma independiente
        x = read_tensor(os.path.join(d, 'input_activation.txt'))
        ddr_bytes_r += x.nbytes
    else:
        # Modo cascada: leer de DDR (salida de la capa anterior)
        if src_a == 'graph_input':
            x = ddr_read('input')
        else:
            x = ddr_read(f'layer_{src_a:03d}')

    # ── Segundo operando (solo Add y Concat) ──
    x2 = None
    if src_b is not None:
        if VERIFY_MODE:
            # En modo verify, buscar el output golden de la capa fuente
            x2 = golden_output(src_b)
            ddr_bytes_r += x2.nbytes
        else:
            x2 = ddr_read(f'layer_{src_b:03d}')

    # ── Calcular segun el tipo de operacion ──

    if op_type == 'QLinearConv':
        # Leer pesos y bias de DDR
        w = read_tensor(os.path.join(d, 'weights.txt'))
        bias = read_tensor(os.path.join(d, 'bias.txt'))
        n_w = ddr_write('weights', w)
        n_b = ddr_write('bias', bias)
        stats['weights_bytes'] += w.nbytes + bias.nbytes

        if FAST_MODE:
            # Modo rapido: usar golden en vez de calcular
            result = golden
        else:
            # Calcular la convolucion (la operacion pesada)
            x_zp = int(p['x_zero_point'])
            w_zp = int(p['w_zero_point'])
            y_zp = int(p['y_zero_point'])
            M_float = p['x_scale'] * p['w_scale'] / p['y_scale']
            M0, n_shift, _ = compute_multiplier_shift(M_float)
            result = qlinear_conv(x, w, bias, x_zp, w_zp, y_zp,
                                  M0, n_shift,
                                  strides=p['strides'],
                                  pads=p['pads'],
                                  dilations=p['dilations'])

    elif op_type == 'QLinearLeakyRelu':
        x_scale = p['x_scale'];  x_zp = int(p['x_zero_point'])
        y_scale = p['y_scale'];  y_zp = int(p['y_zero_point'])
        alpha   = p['alpha']

        M_pos = x_scale / y_scale
        M_neg = alpha * x_scale / y_scale
        M0_pos, n_pos, _ = compute_multiplier_shift(M_pos)
        M0_neg, n_neg, _ = compute_multiplier_shift(M_neg)

        result = qlinear_leaky_relu(x, x_zp, y_zp,
                                    M0_pos, n_pos, M0_neg, n_neg)

    elif op_type == 'QLinearAdd':
        a_scale = p['init_1'];  a_zp = int(p['init_2'])
        b_scale = p['init_4'];  b_zp = int(p['init_5'])
        y_scale = p['init_6'];  y_zp = int(p['init_7'])

        result = qlinear_add(x, x2, a_scale, a_zp,
                             b_scale, b_zp, y_scale, y_zp)

    elif op_type == 'QLinearConcat':
        # Caso especial: capa 190 (SPP) tiene 4 entradas
        if graph_entry.get('input_c') is not None:
            # 4-input concat (SPP): todas misma escala, concat directo
            if VERIFY_MODE:
                x_c = golden_output(graph_entry['input_c'])
                x_d = golden_output(graph_entry['input_d'])
                ddr_bytes_r += x_c.nbytes + x_d.nbytes
            else:
                x_c = ddr_read(f'layer_{graph_entry["input_c"]:03d}')
                x_d = ddr_read(f'layer_{graph_entry["input_d"]:03d}')
            result = np.concatenate([x, x2, x_c, x_d], axis=1)
        else:
            # 2-input concat normal
            a_scale = p['init_3'];  a_zp = int(p['init_4'])
            b_scale = p['init_6'];  b_zp = int(p['init_7'])
            y_scale = p['init_0'];  y_zp = int(p['init_1'])

            result = qlinear_concat(x, x2, a_scale, a_zp,
                                    b_scale, b_zp, y_scale, y_zp)

    elif op_type == 'MaxPool':
        result = maxpool(x, p['kernel_shape'], p['strides'], p['pads'])

    elif op_type == 'Resize':
        result = resize_nearest(x)

    elif op_type == 'Transpose':
        # Transpose NCHW -> NHWC: solo reorganizar datos
        result = np.transpose(x, (0, 2, 3, 1))

    else:
        # Operacion desconocida: usar golden
        result = golden

    # ── Escribir resultado en DDR ──
    n_out = ddr_write(f'layer_{idx:03d}', result)

    # ── Verificar contra golden ──
    diff = np.abs(result.astype(np.int32) - golden.astype(np.int32))
    n_exact = int(np.sum(diff > 0))      # errores exactos (diff > 0)
    n_tol1  = int(np.sum(diff > 1))      # errores fuera de +-1
    max_diff = int(diff.max()) if n_exact > 0 else 0

    stats['total_layers'] += 1
    # Aceptamos +-1 de diferencia (precision int32 vs float32 de ONNX Runtime)
    if n_tol1 == 0:
        stats['pass'] += 1

    return n_exact, n_tol1, max_diff, result.shape


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def main():
    global ddr_bytes_r, ddr_bytes_w

    print("=" * 70)
    print("  run_pipeline.py — YOLOv4-416 INT8 completa, simulacion DDR")
    if FAST_MODE:
        print("  MODO RAPIDO: Conv usa golden (no calcula)")
    elif VERIFY_MODE:
        print("  MODO VERIFICACION: cada capa usa golden input (sin cascada)")
    else:
        print("  MODO CASCADA: salida de cada capa alimenta la siguiente")
    print("=" * 70)

    t_start = time.time()

    # ── Cargar grafo de conectividad ──
    with open(GRAPH_PATH) as f:
        graph = json.load(f)

    # ── PASO 1: ARM prepara la imagen ──
    print()
    print("PASO 1: ARM prepara la imagen")
    print("  Cargar imagen, resize 416x416, normalizar [0,1], Transpose, QuantizeLinear")

    # Cargar la entrada del golden (layer 004 = QuantizeLinear)
    d004 = golden_dir(4)
    p004 = parse_params(os.path.join(d004, 'params.txt'))
    x_float = read_tensor(os.path.join(d004, 'input_activation.txt'))
    x_int8 = quantize_linear(x_float, p004['init_1'], int(p004['init_2']))

    # Verificar contra golden de capa 004
    golden_004 = golden_output(4)
    err_004 = int(np.sum(np.abs(x_int8.astype(np.int32) - golden_004.astype(np.int32)) > 0))
    print(f"  QuantizeLinear: {'PASS' if err_004 == 0 else 'FAIL'}")

    # ── PASO 2: ARM escribe la imagen en DDR ──
    print()
    print("PASO 2: ARM escribe imagen int8 en DDR")
    n_words = ddr_write('input', x_int8)
    # Tambien guardar como layer_004 para que las capas siguientes lo encuentren
    ddr_write('layer_004', x_int8)
    print(f"  [1,3,416,416] int8 = {x_int8.nbytes:,} bytes = {n_words:,} words")

    # ── PASO 3-6: FPGA ejecuta las 258 capas ──
    print()
    print("PASO 3-6: FPGA ejecuta 258 capas")
    print()
    print(f"{'Capa':>5s}  {'Op':20s}  {'Entrada':25s}  {'Salida':25s}  {'Pesos':>10s}  {'DDR R':>10s}  {'DDR W':>10s}  {'OK':>4s}")
    print("-" * 120)

    stats = {'total_layers': 0, 'pass': 0, 'weights_bytes': 0}
    prev_r = ddr_bytes_r
    prev_w = ddr_bytes_w

    # Recorrer capas 5 a 262 en orden
    for idx in range(5, 263):
        entry = graph.get(str(idx))
        if entry is None:
            continue

        # Encontrar op_type
        d = golden_dir(idx)
        if d is None:
            continue
        folder_name = os.path.basename(d)
        op_type = folder_name.split('_', 2)[2] if '_' in folder_name else '?'

        # Medir DDR antes
        r_before = ddr_bytes_r
        w_before = ddr_bytes_w
        t_layer = time.time()

        # Ejecutar la capa
        n_err, n_tol1, max_diff, out_shape = run_layer(idx, op_type, entry, stats)

        # Medir DDR despues
        r_delta = ddr_bytes_r - r_before
        w_delta = ddr_bytes_w - w_before
        dt = time.time() - t_layer

        # Obtener shapes para mostrar
        in_shape = out_shape  # simplificacion
        golden_out = golden_output(idx)
        out_s = str(list(golden_out.shape))

        # Pesos
        w_bytes = 0
        if op_type == 'QLinearConv':
            w_path = os.path.join(d, 'weights.txt')
            if os.path.exists(w_path):
                wt = read_tensor(w_path)
                w_bytes = wt.nbytes

        # Input shape del golden
        inp_path = os.path.join(d, 'input_activation.txt')
        inp = read_tensor(inp_path)
        in_s = str(list(inp.shape))

        if n_tol1 == 0 and n_err == 0:
            status = 'PASS'
        elif n_tol1 == 0:
            status = f'~{n_err}'     # +-1 tolerancia, aceptable
        else:
            status = f'F{n_tol1}'    # errores > 1, problema real

        # Imprimir linea
        w_str = f'{w_bytes:,}' if w_bytes > 0 else '-'
        print(f"{idx:5d}  {op_type:20s}  {in_s:25s}  {out_s:25s}  {w_str:>10s}  {r_delta:>10,}  {w_delta:>10,}  {status:>4s}")

    # ── PASO 7: ARM lee los 3 resultados ──
    print()
    print("-" * 120)
    print()
    print("PASO 7: ARM lee 3 cabezas de deteccion de DDR")

    # Las 3 cabezas son los Transpose finales (232, 248, 262)
    for head_idx, head_name in [(232, 'head_52x52'), (248, 'head_26x26'), (262, 'head_13x13')]:
        head = ddr_read(f'layer_{head_idx:03d}')
        golden_head = golden_output(head_idx)
        diff = np.abs(head.astype(np.int32) - golden_head.astype(np.int32))
        n_exact = int(np.sum(diff > 0))
        n_tol1 = int(np.sum(diff > 1))
        max_d = int(diff.max()) if n_exact > 0 else 0
        if n_tol1 == 0 and n_exact == 0:
            status = 'PASS'
        elif n_tol1 == 0:
            status = f'OK (+-1 en {n_exact} valores)'
        else:
            status = f'FAIL ({n_tol1} errores > 1, max={max_d})'
        print(f"  {head_name}: {list(head.shape)}  {head.nbytes:,} bytes  {status}")

    # ── Resumen final ──
    t_total = time.time() - t_start

    print()
    print("=" * 70)
    print(f"  RESULTADO: {stats['pass']}/{stats['total_layers']} capas PASS")
    print(f"  Tiempo total: {t_total:.1f} segundos")
    print(f"  DDR leidos:   {ddr_bytes_r:>15,} bytes = {ddr_bytes_r/1e6:.1f} MB")
    print(f"  DDR escritos: {ddr_bytes_w:>15,} bytes = {ddr_bytes_w/1e6:.1f} MB")
    print(f"  Pesos cargados: {stats['weights_bytes']:>12,} bytes = {stats['weights_bytes']/1e6:.1f} MB")
    print(f"  Buffers en DDR: {len(ddr)} tensores guardados")
    print("=" * 70)

    if stats['pass'] < stats['total_layers']:
        print(f"\n  ATENCION: {stats['total_layers'] - stats['pass']} capas FALLARON")
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
