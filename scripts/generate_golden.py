#!/usr/bin/env python3
"""
generate_golden.py — Genera referencia golden de la pipeline YOLOv4 INT8.

Para cada nodo del grafo guarda en texto plano:
  - input_activation.txt   tensor de entrada (int8 o float32)
  - output_activation.txt  tensor de salida  (int8 o float32)
  - params.txt             metadatos: shape, dtype, strides, padding,
                           escalas de cuantizacion, zero_points

Para QLinearConv ademas:
  - weights.txt            kernel int8
  - bias.txt               bias int32
  - quant_params.txt       todas las escalas y zero_points

Uso:
  python generate_golden.py [imagen.jpg]

Salida:
  workspace/results/golden/
  ├── layer_004_QuantizeLinear/
  │   ├── input_activation.txt
  │   ├── output_activation.txt
  │   └── params.txt
  ├── layer_005_QLinearConv/
  │   ├── input_activation.txt
  │   ├── weights.txt
  │   ├── bias.txt
  │   ├── output_activation.txt
  │   └── params.txt
  └── ...
"""

import os
import sys
import copy
import warnings
import time

warnings.filterwarnings("ignore")

import numpy as np
import cv2
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

# ── rutas ──────────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\project\vitis-ai\workspace\models\custom\yolov4_int8_qop.onnx"
IMAGES_DIR = r"C:\project\vitis-ai\workspace\results\images_src"
OUT_DIR    = r"C:\project\vitis-ai\workspace\results\golden"

INPUT_H, INPUT_W = 416, 416
INT8_OPS  = {"QLinearConv", "QLinearLeakyRelu", "QLinearAdd",
             "QLinearConcat", "QuantizeLinear", "MaxPool"}
FLOAT_OPS = {"DequantizeLinear"}

MAX_VALUES_ACT    = None  # sin limite — todos los valores
MAX_VALUES_WEIGHT = None  # sin limite — todos los valores


# ── preproceso ─────────────────────────────────────────────────────────────────
def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]
    scale  = min(INPUT_H / orig_h, INPUT_W / orig_w)
    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded  = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
    pad_y   = (INPUT_H - new_h) // 2
    pad_x   = (INPUT_W - new_w) // 2
    padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    blob = padded.astype(np.float32) / 255.0
    return np.expand_dims(blob, 0)


# ── construir modelo con todos los outputs intermedios ─────────────────────────
def build_full_output_model(model):
    model2 = copy.deepcopy(model)
    graph  = model2.graph
    existing_out = set(o.name for o in graph.output)
    init_names   = set(i.name for i in graph.initializer)
    node_outputs = []
    for idx, node in enumerate(graph.node):
        for out_name in node.output:
            if not out_name or out_name in existing_out or out_name in init_names:
                continue
            if node.op_type in INT8_OPS:
                dtype = TensorProto.INT8
            elif node.op_type in FLOAT_OPS:
                dtype = TensorProto.FLOAT
            elif node.op_type == "Transpose":
                dtype = TensorProto.FLOAT if "quantized" not in out_name else TensorProto.INT8
            elif node.op_type == "Resize":
                dtype = TensorProto.INT8
            else:
                dtype = TensorProto.FLOAT
            graph.output.append(
                helper.make_tensor_value_info(out_name, dtype, None)
            )
            existing_out.add(out_name)
            node_outputs.append((idx, node.op_type, out_name))
    return model2, node_outputs


# ── volcar tensor a texto plano ────────────────────────────────────────────────
def tensor_to_text(arr, max_vals=None):
    """Devuelve lista de lineas con el contenido del tensor."""
    flat = arr.flatten()
    lines = []
    lines.append(f"shape: {list(arr.shape)}")
    lines.append(f"dtype: {arr.dtype}")
    lines.append(f"numel: {flat.size}")
    lines.append(f"min:   {float(flat.min()):.6f}")
    lines.append(f"max:   {float(flat.max()):.6f}")
    lines.append(f"mean:  {float(flat.astype(np.float32).mean()):.6f}")
    lines.append(f"std:   {float(flat.astype(np.float32).std()):.6f}")
    lines.append("---")
    truncated = max_vals is not None and flat.size > max_vals
    vals = flat[:max_vals] if truncated else flat
    # Formato: enteros para int8/int32, decimales para float
    if arr.dtype in (np.int8, np.int32, np.int64):
        row, rowlen = [], 0
        for v in vals:
            tok = str(int(v))
            if rowlen + len(tok) + 1 > 100:
                lines.append(" ".join(row))
                row, rowlen = [], 0
            row.append(tok)
            rowlen += len(tok) + 1
        if row:
            lines.append(" ".join(row))
    else:
        row, rowlen = [], 0
        for v in vals:
            tok = f"{float(v):.6f}"
            if rowlen + len(tok) + 1 > 100:
                lines.append(" ".join(row))
                row, rowlen = [], 0
            row.append(tok)
            rowlen += len(tok) + 1
        if row:
            lines.append(" ".join(row))
    if truncated:
        lines.append(f"... ({flat.size - max_vals} valores omitidos, "
                     f"total={flat.size})")
    return lines


# ── guardar fichero de texto ───────────────────────────────────────────────────
def write_txt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ── extraer atributos de un nodo onnx ─────────────────────────────────────────
def node_attrs(node):
    attrs = {}
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.INT:
            attrs[attr.name] = attr.i
        elif attr.type == onnx.AttributeProto.FLOAT:
            attrs[attr.name] = attr.f
        elif attr.type == onnx.AttributeProto.INTS:
            attrs[attr.name] = list(attr.ints)
        elif attr.type == onnx.AttributeProto.FLOATS:
            attrs[attr.name] = list(attr.floats)
        elif attr.type == onnx.AttributeProto.STRING:
            attrs[attr.name] = attr.s.decode()
    return attrs


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    # Imagen de entrada
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        img_path = sys.argv[1]
    else:
        imgs = sorted([f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(".jpg")])
        if not imgs:
            print(f"ERROR: no hay imagenes en {IMAGES_DIR}")
            sys.exit(1)
        img_path = os.path.join(IMAGES_DIR, imgs[0])

    print("=" * 72)
    print("  YOLOv4 INT8 — Generacion de referencia golden")
    print(f"  Modelo : {MODEL_PATH}")
    print(f"  Imagen : {img_path}")
    print(f"  Salida : {OUT_DIR}")
    print("=" * 72)

    img_bgr = cv2.imread(img_path)
    blob    = preprocess(img_bgr)

    # Cargar modelo y construir mapa de initializers
    model    = onnx.load(MODEL_PATH)
    init_map = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

    # Construir modelo con todos los outputs
    model_full, node_outputs = build_full_output_model(model)
    sess = ort.InferenceSession(model_full.SerializeToString(),
                                providers=["CPUExecutionProvider"])

    # Ejecutar inferencia
    print("\nEjecutando inferencia...")
    t0 = time.perf_counter()
    all_tensors_list = sess.run(None, {"image_input:0": blob})
    t1 = time.perf_counter()
    print(f"  Tiempo: {(t1-t0)*1000:.0f} ms")

    all_out_names = [o.name for o in sess.get_outputs()]
    act_map = {name: tensor for name, tensor in zip(all_out_names, all_tensors_list)}
    # Incluir el input del grafo
    act_map["image_input:0"] = blob

    # Outputs originales del grafo (las 3 cabezas de deteccion)
    orig_out_names = [o.name for o in model.graph.output]
    for name in orig_out_names:
        if name not in [no[2] for no in node_outputs]:
            node_outputs.append((-1, "GraphOutput", name))

    # Ordenar por indice de nodo
    node_outputs.sort(key=lambda x: x[0])

    print(f"\nGenerando golden para {len(model.graph.node)} nodos...\n")

    # Construir mapa nodo_output -> nodo para acceder a atributos e inputs
    out_to_node = {}
    for node in model.graph.node:
        for out in node.output:
            if out:
                out_to_node[out] = node

    processed = 0
    for seq_idx, (node_idx, op_type, out_name) in enumerate(node_outputs):
        if out_name not in act_map:
            continue

        node = out_to_node.get(out_name)
        out_tensor = act_map[out_name]

        # Carpeta de esta capa
        layer_dir = os.path.join(OUT_DIR, f"layer_{seq_idx:03d}_{op_type}")
        os.makedirs(layer_dir, exist_ok=True)

        # ── output_activation.txt ─────────────────────────────────────────────
        out_lines = [f"=== OUTPUT — layer {seq_idx:03d} {op_type} ==="]
        out_lines += tensor_to_text(out_tensor, MAX_VALUES_ACT)
        write_txt(os.path.join(layer_dir, "output_activation.txt"), out_lines)

        if node is None:
            processed += 1
            continue

        # ── input_activation.txt ──────────────────────────────────────────────
        # El primer input que NO sea un initializer es la activacion de entrada
        inp_act_name = None
        for inp in node.input:
            if inp and inp not in init_map:
                inp_act_name = inp
                break

        if inp_act_name and inp_act_name in act_map:
            in_tensor = act_map[inp_act_name]
            in_lines  = [f"=== INPUT ACTIVATION — layer {seq_idx:03d} {op_type} ==="]
            in_lines += tensor_to_text(in_tensor, MAX_VALUES_ACT)
            write_txt(os.path.join(layer_dir, "input_activation.txt"), in_lines)

        # ── pesos y parametros especificos por op ─────────────────────────────
        attrs = node_attrs(node)

        if op_type == "QLinearConv":
            # inputs: x, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp, [bias]
            inp_names = list(node.input)
            def get_init(idx):
                return init_map.get(inp_names[idx]) if idx < len(inp_names) else None

            w       = get_init(3)
            w_scale = get_init(4)
            w_zp    = get_init(5)
            y_scale = get_init(6)
            y_zp    = get_init(7)
            bias    = get_init(8)
            x_scale = get_init(1)
            x_zp    = get_init(2)

            # weights.txt
            if w is not None:
                w_lines = [f"=== WEIGHTS — layer {seq_idx:03d} QLinearConv ==="]
                w_lines += tensor_to_text(w, MAX_VALUES_WEIGHT)
                write_txt(os.path.join(layer_dir, "weights.txt"), w_lines)

            # bias.txt
            if bias is not None:
                b_lines = [f"=== BIAS — layer {seq_idx:03d} QLinearConv ==="]
                b_lines += tensor_to_text(bias)
                write_txt(os.path.join(layer_dir, "bias.txt"), b_lines)

            # params.txt con todo
            p = [f"=== PARAMS — layer {seq_idx:03d} QLinearConv ===",
                 f"op_type       : QLinearConv",
                 f"input_shape   : {list(in_tensor.shape) if inp_act_name and inp_act_name in act_map else 'N/A'}",
                 f"weight_shape  : {list(w.shape) if w is not None else 'N/A'}",
                 f"output_shape  : {list(out_tensor.shape)}",
                 f"",
                 f"x_scale       : {float(x_scale.flat[0]):.8f}" if x_scale is not None else "x_scale : N/A",
                 f"x_zero_point  : {int(x_zp.flat[0])}" if x_zp is not None else "x_zero_point : N/A",
                 f"w_scale       : {float(w_scale.flat[0]):.8f}" if w_scale is not None else "w_scale : N/A",
                 f"w_zero_point  : {int(w_zp.flat[0])}" if w_zp is not None else "w_zero_point : N/A",
                 f"y_scale       : {float(y_scale.flat[0]):.8f}" if y_scale is not None else "y_scale : N/A",
                 f"y_zero_point  : {int(y_zp.flat[0])}" if y_zp is not None else "y_zero_point : N/A",
                 f"",
                 f"dilations     : {attrs.get('dilations', [1,1])}",
                 f"group         : {attrs.get('group', 1)}",
                 f"kernel_shape  : {attrs.get('kernel_shape', 'N/A')}",
                 f"pads          : {attrs.get('pads', [0,0,0,0])}",
                 f"strides       : {attrs.get('strides', [1,1])}",
                 ]
            write_txt(os.path.join(layer_dir, "params.txt"), p)

        elif op_type in ("QLinearLeakyRelu",):
            inp_names = list(node.input)
            x_scale = init_map.get(inp_names[1]) if len(inp_names) > 1 else None
            x_zp    = init_map.get(inp_names[2]) if len(inp_names) > 2 else None
            y_scale = init_map.get(inp_names[3]) if len(inp_names) > 3 else None
            y_zp    = init_map.get(inp_names[4]) if len(inp_names) > 4 else None
            p = [f"=== PARAMS — layer {seq_idx:03d} {op_type} ===",
                 f"op_type      : {op_type}",
                 f"input_shape  : {list(in_tensor.shape) if inp_act_name and inp_act_name in act_map else 'N/A'}",
                 f"output_shape : {list(out_tensor.shape)}",
                 f"alpha        : {attrs.get('alpha', 0.1)}",
                 f"x_scale      : {float(x_scale.flat[0]):.8f}" if x_scale is not None else "x_scale : N/A",
                 f"x_zero_point : {int(x_zp.flat[0])}" if x_zp is not None else "x_zero_point : N/A",
                 f"y_scale      : {float(y_scale.flat[0]):.8f}" if y_scale is not None else "y_scale : N/A",
                 f"y_zero_point : {int(y_zp.flat[0])}" if y_zp is not None else "y_zero_point : N/A",
                 ]
            write_txt(os.path.join(layer_dir, "params.txt"), p)

        else:
            # Para el resto de ops: params genericos
            p = [f"=== PARAMS — layer {seq_idx:03d} {op_type} ===",
                 f"op_type      : {op_type}",
                 f"input_shape  : {list(in_tensor.shape) if inp_act_name and inp_act_name in act_map else 'N/A'}",
                 f"output_shape : {list(out_tensor.shape)}",
                 ]
            for k, v in attrs.items():
                p.append(f"{k:<15}: {v}")
            # Escalas de cuantizacion si existen en los inputs
            for i, inp in enumerate(node.input):
                if inp in init_map:
                    arr = init_map[inp]
                    if arr.size == 1:
                        p.append(f"init[{i}] {inp[:40]:<40}: {arr.flat[0]:.8f}  shape={list(arr.shape)}  dtype={arr.dtype}")
            write_txt(os.path.join(layer_dir, "params.txt"), p)

        processed += 1
        print(f"  [{seq_idx:03d}] {op_type:<22}  in={list(in_tensor.shape) if inp_act_name and inp_act_name in act_map else '?'}  out={list(out_tensor.shape)}")

    print(f"\n{'='*72}")
    print(f"  Golden generado: {processed} capas en {OUT_DIR}")
    print(f"  Estructura: golden/layer_NNN_OpType/")
    print(f"    input_activation.txt  <- tensor de entrada exacto")
    print(f"    output_activation.txt <- tensor de salida esperado (golden)")
    print(f"    weights.txt           <- pesos int8 (solo QLinearConv)")
    print(f"    bias.txt              <- bias int32 (solo QLinearConv)")
    print(f"    params.txt            <- shapes, strides, escalas, zero_points")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
