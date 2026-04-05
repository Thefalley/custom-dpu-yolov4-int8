#!/usr/bin/env python3
"""
mini_compiler.py — Fase 1 del compilador para DPU custom en ZedBoard

Lee yolov4_int8_qop.onnx y genera:
  - Mapa completo de capas con parámetros DPU (fix_point, shift_cut, shift_bias)
  - yolov4_layers.json   → descripción de cada capa en orden de ejecución
  - yolov4_weights.bin   → pesos int8 aplanados de todas las capas Conv
  - yolov4_mc_code.txt   → pseudo-ensamblador DPU (CONVINIT/LOAD/CONV/SAVE/...)

Referencia ISA: dpuczdx8g_isa0.h (Zynq-7000 / ZedBoard)
"""

import os
import json
import math
import struct
import numpy as np
import onnx
from onnx import numpy_helper
from collections import defaultdict

MODEL_PATH   = "C:/project/vitis-ai/workspace/models/custom/yolov4_int8_qop.onnx"
OUT_DIR      = "C:/project/vitis-ai/workspace/compiler_output"
os.makedirs(OUT_DIR, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────────

def scale2pos(scale):
    """Convierte un scale float32 ONNX a fix_point (pos) de Vitis-AI.
    scale = 2^(-pos)  →  pos = round(-log2(scale))
    """
    if scale == 0:
        return 127
    return int(round(-math.log2(float(scale))))

def pos2scale(pos):
    """Inverso: fix_point → scale."""
    return 2.0 ** (-pos)

def scale_error_pct(scale_orig, pos):
    """Error porcentual entre el scale original y el aproximado 2^(-pos)."""
    approx = pos2scale(pos)
    return abs(approx - scale_orig) / scale_orig * 100.0

def get_init(init_map, name):
    """Obtiene un array numpy de un inicializador ONNX."""
    if name not in init_map:
        return None
    return numpy_helper.to_array(init_map[name])

def scalar(arr):
    """Devuelve el valor escalar de un array de 1 elemento."""
    return float(arr.flat[0])

# ── cargar modelo ──────────────────────────────────────────────────────────────

print("=" * 72)
print("  YOLOv4 INT8 — Mini Compilador DPU (Fase 1: Análisis)")
print("=" * 72)
print(f"\nCargando {MODEL_PATH}...")
model = onnx.load(MODEL_PATH)
graph = model.graph

init_map = {t.name: t for t in graph.initializer}

# Mapa tensor_name → nodo productor
producer = {}
for node in graph.node:
    for out in node.output:
        producer[out] = node

# ── clasificar nodos ───────────────────────────────────────────────────────────

dpu_ops  = {"QLinearConv", "QLinearLeakyRelu", "QLinearAdd", "QLinearConcat"}
cpu_ops  = {"Resize", "Transpose", "MaxPool", "DequantizeLinear", "QuantizeLinear"}

dpu_nodes = [n for n in graph.node if n.op_type in dpu_ops]
cpu_nodes = [n for n in graph.node if n.op_type in cpu_ops]

print(f"\nNodos totales: {len(graph.node)}")
print(f"  DPU subgraph : {len(dpu_nodes)}")
print(f"  CPU subgraph : {len(cpu_nodes)}")
print()

from collections import Counter
op_counts = Counter(n.op_type for n in graph.node)
for op, cnt in sorted(op_counts.items(), key=lambda x: -x[1]):
    tag = "[DPU]" if op in dpu_ops else "[CPU]"
    print(f"  {tag} {op:<30} × {cnt}")

# ── analizar QLinearConv ───────────────────────────────────────────────────────

print("\n" + "=" * 72)
print("  ANÁLISIS DE CAPAS QLinearConv")
print("=" * 72)

conv_layers = []
weight_blobs = []    # lista de arrays int8
weight_offset = 0   # offset acumulado en weights.bin

for idx, node in enumerate(n for n in graph.node if n.op_type == "QLinearConv"):
    inp = node.input

    # Extraer parámetros
    x_scale_arr  = get_init(init_map, inp[1])
    x_zp_arr     = get_init(init_map, inp[2])
    w_arr        = get_init(init_map, inp[3])   # pesos int8
    w_scale_arr  = get_init(init_map, inp[4])
    w_zp_arr     = get_init(init_map, inp[5])
    y_scale_arr  = get_init(init_map, inp[6])
    y_zp_arr     = get_init(init_map, inp[7])
    b_arr        = get_init(init_map, inp[8]) if len(inp) > 8 and inp[8] in init_map else None

    x_scale = scalar(x_scale_arr)
    x_zp    = int(scalar(x_zp_arr))
    y_scale = scalar(y_scale_arr)
    y_zp    = int(scalar(y_zp_arr))

    # w_scale puede ser por-canal (array) o escalar
    if w_scale_arr.ndim == 0 or w_scale_arr.size == 1:
        w_scale = scalar(w_scale_arr)
        w_scale_perchannel = False
    else:
        w_scale = float(w_scale_arr.mean())   # media para resumen
        w_scale_perchannel = True
    w_zp = int(scalar(w_zp_arr)) if w_zp_arr is not None else 0

    # fix_points
    pos_x = scale2pos(x_scale)
    pos_w = scale2pos(w_scale)
    pos_y = scale2pos(y_scale)

    # shift_cut: cuánto desplazar el acumulador int32 para volver a int8
    # acc_int32 = Σ(x_int8 × w_int8)  →  escala real = x_scale × w_scale
    # output_int8 = acc_int32 × (x_scale × w_scale) / y_scale
    # Con potencias de 2: shift_cut = pos_y - pos_x - pos_w
    shift_cut  = pos_y - pos_x - pos_w
    # Si negativo: shift left (multiplicar) — más difícil en hardware puro
    shift_cut_exact = -math.log2(x_scale * w_scale / y_scale)

    # shift_bias: escala del bias int32 respecto al output
    # bias_real = bias_int32 × (x_scale × w_scale)
    # shift para dequantizar bias a misma escala que acc antes de shift_cut
    shift_bias = pos_x + pos_w  # = -log2(x_scale * w_scale)

    # Atributos de convolución
    attrs = {a.name: a for a in node.attribute}
    kernel_shape = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else [1, 1]
    strides      = list(attrs["strides"].ints)      if "strides"      in attrs else [1, 1]
    pads         = list(attrs["pads"].ints)          if "pads"         in attrs else [0, 0, 0, 0]
    dilations    = list(attrs["dilations"].ints)     if "dilations"    in attrs else [1, 1]
    group        = attrs["group"].i                  if "group"        in attrs else 1

    # Shape de pesos: (C_out, C_in/group, kH, kW)  en ONNX
    # La DPU YOLOv4 usa layout NHWC, pesos en (C_out, kH, kW, C_in)
    w_shape = w_arr.shape  # (C_out, C_in, kH, kW)
    c_out, c_in_g, kH, kW = w_shape
    c_in = c_in_g * group

    # Bias info
    has_bias = b_arr is not None
    b_size   = b_arr.size if has_bias else 0

    # Errores de aproximación PoT
    err_x = scale_error_pct(x_scale, pos_x)
    err_w = scale_error_pct(w_scale, pos_w)
    err_y = scale_error_pct(y_scale, pos_y)

    layer_info = {
        "idx":         idx,
        "name":        node.output[0],
        "op":          "QLinearConv",
        # Shapes
        "c_in":        c_in,
        "c_out":       c_out,
        "kernel":      [kH, kW],
        "strides":     strides,
        "pads":        pads,
        "group":       group,
        "depthwise":   (group == c_in and group > 1),
        # Scales originales (float32 del ONNX)
        "x_scale":     x_scale,
        "w_scale":     w_scale,
        "y_scale":     y_scale,
        "x_zp":        x_zp,
        "w_zp":        w_zp,
        "y_zp":        y_zp,
        "w_scale_perchannel": w_scale_perchannel,
        # fix_points (para DPU con PoT)
        "pos_x":       pos_x,
        "pos_w":       pos_w,
        "pos_y":       pos_y,
        # Shifts para hardware
        "shift_cut":   shift_cut,           # shift derecha del acumulador
        "shift_cut_exact": round(shift_cut_exact, 4),
        "shift_bias":  shift_bias,          # escala de bias
        # Error de aproximación PoT
        "pot_err_x_pct": round(err_x, 2),
        "pot_err_w_pct": round(err_w, 2),
        "pot_err_y_pct": round(err_y, 2),
        # Pesos
        "has_bias":    has_bias,
        "weights_shape": list(w_shape),
        "weights_offset_bytes": weight_offset,
        "weights_size_bytes":   w_arr.size,
        # Stats de pesos
        "w_int8_min":  int(w_arr.min()),
        "w_int8_max":  int(w_arr.max()),
        "w_sparsity":  round(float((w_arr == 0).mean()) * 100, 1),
    }

    conv_layers.append(layer_info)
    weight_blobs.append(w_arr.astype(np.int8).flatten())
    weight_offset += w_arr.size

# ── analizar LeakyRelu ────────────────────────────────────────────────────────

leaky_layers = []
for idx, node in enumerate(n for n in graph.node if n.op_type == "QLinearLeakyRelu"):
    inp = node.input
    x_scale_arr = get_init(init_map, inp[1])
    x_zp_arr    = get_init(init_map, inp[2])
    y_scale_arr = get_init(init_map, inp[3])
    y_zp_arr    = get_init(init_map, inp[4])

    alpha = next((a.f for a in node.attribute if a.name == "alpha"), 0.1)

    x_scale = scalar(x_scale_arr)
    y_scale = scalar(y_scale_arr)
    pos_x = scale2pos(x_scale)
    pos_y = scale2pos(y_scale)
    shift_leaky = pos_y - pos_x

    # alpha = 0.1 → aproximar como fracción de potencia de 2
    # 0.1 ≈ 13/128 → alpha_M=13, alpha_n=7   (error 1.6%)
    # 0.1 ≈  1/16  → alpha_M=1,  alpha_n=4   (error 60% — demasiado)
    # Mejor: buscar la mejor aproximación M/2^n con n≤8
    best_err = float('inf')
    best_M, best_n = 1, 4
    for n_bits in range(4, 12):
        M = round(alpha * (1 << n_bits))
        if M == 0: continue
        approx = M / (1 << n_bits)
        err = abs(approx - alpha) / alpha
        if err < best_err:
            best_err = err
            best_M, best_n = M, n_bits

    leaky_layers.append({
        "idx": idx,
        "name": node.output[0],
        "op": "QLinearLeakyRelu",
        "alpha": alpha,
        "alpha_M": best_M,
        "alpha_n": best_n,
        "alpha_approx": round(best_M / (1 << best_n), 6),
        "alpha_err_pct": round(best_err * 100, 2),
        "x_scale": x_scale, "y_scale": y_scale,
        "pos_x": pos_x, "pos_y": pos_y,
        "shift_leaky": shift_leaky,
    })

# ── analizar Add (shortcuts residuales) ───────────────────────────────────────

add_layers = []
for idx, node in enumerate(n for n in graph.node if n.op_type == "QLinearAdd"):
    inp = node.input
    a_scale  = scalar(get_init(init_map, inp[1]))
    b_scale  = scalar(get_init(init_map, inp[4]))
    y_scale  = scalar(get_init(init_map, inp[6]))
    pos_a = scale2pos(a_scale)
    pos_b = scale2pos(b_scale)
    pos_y = scale2pos(y_scale)
    add_layers.append({
        "idx": idx, "op": "QLinearAdd",
        "pos_a": pos_a, "pos_b": pos_b, "pos_y": pos_y,
        "shift_a": pos_y - pos_a,  # shift para normalizar A a escala Y
        "shift_b": pos_y - pos_b,  # shift para normalizar B a escala Y
    })

# ── analizar nodos CPU ─────────────────────────────────────────────────────────

cpu_layer_info = []
for node in cpu_nodes:
    cpu_layer_info.append({
        "op": node.op_type,
        "inputs": list(node.input),
        "outputs": list(node.output),
        "attrs": {a.name: (list(a.ints) or list(a.floats) or a.i or a.f or a.s.decode() if a.s else None)
                  for a in node.attribute}
    })

# ── guardar weights.bin ───────────────────────────────────────────────────────

weights_flat = np.concatenate(weight_blobs).astype(np.int8)
weights_path = os.path.join(OUT_DIR, "yolov4_weights.bin")
weights_flat.tofile(weights_path)
print(f"\nPesos guardados: {weights_path}")
print(f"  Total pesos int8: {weights_flat.size:,} bytes ({weights_flat.size/1024/1024:.1f} MB)")

# ── guardar JSON completo ─────────────────────────────────────────────────────

result = {
    "model": "yolov4_int8_qop.onnx",
    "summary": {
        "total_nodes":     len(graph.node),
        "dpu_nodes":       len(dpu_nodes),
        "cpu_nodes":       len(cpu_nodes),
        "qlinearconv":     len(conv_layers),
        "qlinearleakyrelu":len(leaky_layers),
        "qlinearadd":      len(add_layers),
        "total_weights_bytes": int(weights_flat.size),
        "depthwise_convs": sum(1 for l in conv_layers if l["depthwise"]),
    },
    "conv_layers":  conv_layers,
    "leaky_layers": leaky_layers,
    "add_layers":   add_layers,
    "cpu_layers":   cpu_layer_info,
}

json_path = os.path.join(OUT_DIR, "yolov4_layers.json")
with open(json_path, "w") as f:
    json.dump(result, f, indent=2)
print(f"JSON guardado:  {json_path}")

# ── generar pseudo-ensamblador ────────────────────────────────────────────────

asm_lines = []
asm_lines.append("; YOLOv4 INT8 — Pseudo-ensamblador DPU (ISA0 DPUCZDX8G)")
asm_lines.append("; Cada CONVINIT va seguido de LOAD(input)+LOAD(weights)+CONV+SAVE")
asm_lines.append("; shift_cut: desplazamiento aritmético del acumulador int32 → int8")
asm_lines.append("; shift_bias: escala del bias int32")
asm_lines.append("")

for layer in conv_layers:
    asm_lines.append(f"; ── Capa {layer['idx']:3d}: {layer['c_in']}→{layer['c_out']} "
                     f"kernel={layer['kernel']} stride={layer['strides']} "
                     f"{'DW' if layer['depthwise'] else '  '}")
    asm_lines.append(f";    pos_x={layer['pos_x']} pos_w={layer['pos_w']} pos_y={layer['pos_y']}")
    asm_lines.append(f";    shift_cut={layer['shift_cut']} (exacto={layer['shift_cut_exact']}) "
                     f"shift_bias={layer['shift_bias']}")
    asm_lines.append(f";    PoT err: x={layer['pot_err_x_pct']}% w={layer['pot_err_w_pct']}% y={layer['pot_err_y_pct']}%")

    act = "LEAKYRELU" if True else "RELU"  # YOLOv4 usa LeakyReLU en todo
    op  = "DPTWISE" if layer["depthwise"] else "CONV"
    init_op = "DWINIT" if layer["depthwise"] else "CONVINIT"

    asm_lines.append(f"  {init_op:<10} kernel={layer['kernel'][0]}x{layer['kernel'][1]} "
                     f"stride={layer['strides'][0]} shift_cut={layer['shift_cut']} "
                     f"shift_bias={layer['shift_bias']} act={act} "
                     f"x_zp={layer['x_zp']} y_zp={layer['y_zp']}")
    asm_lines.append(f"  LOAD       reg_id=0 channel={layer['c_in']}  ; input int8")
    asm_lines.append(f"  LOAD       reg_id=1 channel={layer['c_out']} ; weights int8 "
                     f"(offset={layer['weights_offset_bytes']} bytes)")
    if layer["has_bias"]:
        asm_lines.append(f"  LOAD       reg_id=1 channel={layer['c_out']} ; bias int32")
    asm_lines.append(f"  {op:<10} c_in={layer['c_in']} c_out={layer['c_out']}")
    asm_lines.append(f"  SAVE       reg_id=2 channel={layer['c_out']}  ; output int8")
    asm_lines.append("")

asm_lines.append("  END")

asm_path = os.path.join(OUT_DIR, "yolov4_mc_code.asm")
with open(asm_path, "w", encoding="utf-8") as f:
    f.write("\n".join(asm_lines))
print(f"ASM guardado:   {asm_path}")

# ── reporte en pantalla ───────────────────────────────────────────────────────

print("\n" + "=" * 72)
print("  RESUMEN DE CAPAS CONV (primeras 10 + últimas 3)")
print("=" * 72)
print(f"{'Idx':>4} {'C_in':>5} {'C_out':>5} {'Kern':>6} {'Str':>4} "
      f"{'pos_x':>6} {'pos_w':>6} {'pos_y':>6} "
      f"{'shcut':>6} {'shbias':>7} {'DW':>3} {'Err%':>6}")
print("-" * 72)

shown = conv_layers[:10] + (["..."] if len(conv_layers) > 13 else []) + conv_layers[-3:]
for layer in shown:
    if layer == "...":
        print(f"  ... {len(conv_layers)-13} capas intermedias ...")
        continue
    dw = "DW" if layer["depthwise"] else ""
    err_max = max(layer["pot_err_x_pct"], layer["pot_err_w_pct"], layer["pot_err_y_pct"])
    flag = " <-- shift negativo!" if layer["shift_cut"] < 0 else ""
    print(f"{layer['idx']:>4} {layer['c_in']:>5} {layer['c_out']:>5} "
          f"{str(layer['kernel']):>6} {str(layer['strides']):>4} "
          f"{layer['pos_x']:>6} {layer['pos_w']:>6} {layer['pos_y']:>6} "
          f"{layer['shift_cut']:>6} {layer['shift_bias']:>7} {dw:>3} {err_max:>6.1f}%{flag}")

print()
# Estadísticas de shift_cut
cuts = [l["shift_cut"] for l in conv_layers]
print(f"shift_cut: min={min(cuts)}  max={max(cuts)}  negativo={sum(1 for c in cuts if c<0)}")
neg_layers = [l for l in conv_layers if l["shift_cut"] < 0]
if neg_layers:
    print(f"  AVISO: {len(neg_layers)} capas con shift_cut negativo (requieren shift LEFT):")
    for l in neg_layers:
        print(f"    capa {l['idx']}: shift_cut={l['shift_cut']} exacto={l['shift_cut_exact']}")

print()
print("=" * 72)
print("  RESUMEN LeakyRelu")
print("=" * 72)
if leaky_layers:
    first = leaky_layers[0]
    print(f"  alpha = {first['alpha']:.4f}")
    print(f"  Aproximación M/2^n: {first['alpha_M']}/{2**first['alpha_n']} "
          f"= {first['alpha_approx']:.6f}  (error {first['alpha_err_pct']}%)")
    print(f"  En hardware: output_neg = (x_int8 × {first['alpha_M']}) >> {first['alpha_n']}")

print()
print("=" * 72)
print("  NODOS CPU (fuera de la DPU)")
print("=" * 72)
for cl in cpu_layer_info:
    print(f"  [{cl['op']}]  {cl['outputs'][0] if cl['outputs'] else ''}")
    for k, v in cl['attrs'].items():
        print(f"    {k}: {v}")

print()
print("=" * 72)
print("  ARCHIVOS GENERADOS")
print("=" * 72)
print(f"  {weights_path}")
print(f"    {weights_flat.size:,} bytes de pesos int8")
print(f"  {json_path}")
print(f"    {len(conv_layers)} capas Conv + {len(leaky_layers)} LeakyRelu + {len(add_layers)} Add")
print(f"  {asm_path}")
print(f"    {sum(1 for l in asm_lines if l.strip().startswith(('CONV','LOAD','SAVE','INIT','DW','END')))} instrucciones")
print()
print("  PROXIMOS PASOS:")
print("  1. Revisar shift_cut negativos -> decidir PowerOfTwo o multiplicador M")
print("  2. Implementar tiling espacial (H_tile) para capas que no caben en BRAM")
print("  3. Generar mc_code binario real (structs Load/Save/ConvInit en C)")
print("  4. Verificar en ONNX Runtime que shift_cut approx da mismo resultado")
