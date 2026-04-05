#!/usr/bin/env python3
"""
build_graph.py  --  Build the connectivity graph of a YOLOv4-416 INT8 ONNX model
by matching quantisation scales from the golden-reference params.txt files.

Strategy
--------
Every quantised layer carries scale/zero-point metadata.  By matching the
"output scale" of one layer to the "input scale" of the next we can
reconstruct the data-flow graph without having to read any activation
tensors.

Layer types and their scale conventions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  QLinearConv / QLinearLeakyRelu:
      x_scale  -> input scale   (matches predecessor's output scale)
      y_scale  -> output scale

  QLinearAdd:
      init[1]  -> first-input  scale  (input_a)
      init[4]  -> second-input scale  (input_b)
      init[6]  -> output scale        (acts as y_scale)

  QLinearConcat (2 inputs):
      init[3]  -> first-input  scale  (input_a)
      init[6]  -> second-input scale  (input_b)
      init[0]  -> output scale        (acts as y_scale)

  QLinearConcat (4 inputs -- SPP layer 190):
      init[3]  -> input 1 scale
      init[6]  -> input 2 scale
      init[9]  -> input 3 scale
      init[12] -> input 4 scale
      init[0]  -> output scale

  QuantizeLinear (layer 4):
      init[1]  -> output scale  (acts as y_scale)

  MaxPool / Resize / Transpose:
      No scales -- they are "pass-through" on quantisation parameters.
      Their output scale equals their input scale, so we propagate the
      y_scale of the preceding layer through them.

  GraphOutput (layers 0-2):
      These are the network's three YOLO detection outputs.
      init[1] -> the scale of the tensor they consume.

Output
------
A JSON file   graph_connectivity.json   with entries:
    "<layer_idx>": {"input_a": <int>, "input_b": <int|null>}

For the 4-input SPP Concat (layer 190) we store all four inputs:
    "190": {"input_a": .., "input_b": .., "input_c": .., "input_d": ..}
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

GOLDEN_DIR = Path(r"C:\project\vitis-ai\workspace\results\golden")
OUT_JSON   = Path(r"C:\project\vitis-ai\workspace\results\graph_connectivity.json")

# ---------------------------------------------------------------------------
# 1.  Discover all layer folders
# ---------------------------------------------------------------------------
layer_re = re.compile(r"layer_(\d{3})_(.+)")

folders = {}          # idx -> (op_type, folder_path)
for entry in sorted(GOLDEN_DIR.iterdir()):
    m = layer_re.match(entry.name)
    if m:
        idx = int(m.group(1))
        op  = m.group(2)
        folders[idx] = (op, entry)

print(f"Found {len(folders)} layer folders  (indices {min(folders)}..{max(folders)})")

# ---------------------------------------------------------------------------
# 2.  Parse params.txt for every layer
# ---------------------------------------------------------------------------
def parse_params(path):
    """Return a dict with scalar fields and a sub-dict 'inits' keyed by index."""
    params = {"inits": {}}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("==="):
                continue
            # init[N] ...  : value  shape=... dtype=...
            m_init = re.match(r"init\[(\d+)\]\s+\S+\s*:\s*([\-\d.eE+]+)", line)
            if m_init:
                params["inits"][int(m_init.group(1))] = float(m_init.group(2))
                continue
            # key : value
            m_kv = re.match(r"(\w+)\s*:\s*(.+)", line)
            if m_kv:
                key = m_kv.group(1)
                val = m_kv.group(2).strip()
                # Try numeric
                try:
                    val = float(val)
                except ValueError:
                    pass
                params[key] = val
    return params

all_params = {}
for idx, (op, folder) in folders.items():
    pfile = folder / "params.txt"
    if pfile.exists():
        all_params[idx] = parse_params(pfile)
        all_params[idx]["_op"] = op

# ---------------------------------------------------------------------------
# 2b. Parse input/output shapes from activation files (for shape matching)
# ---------------------------------------------------------------------------
def read_shape(filepath):
    """Read the shape line from an activation file header."""
    try:
        with open(filepath, "r") as f:
            for line in f:
                if line.startswith("shape:"):
                    return line.strip()
        return None
    except FileNotFoundError:
        return None

input_shapes = {}   # idx -> shape string
output_shapes = {}  # idx -> shape string
for idx, (op, folder) in folders.items():
    inp = folder / "input_activation.txt"
    out = folder / "output_activation.txt"
    s = read_shape(inp)
    if s:
        input_shapes[idx] = s
    s = read_shape(out)
    if s:
        output_shapes[idx] = s

# ---------------------------------------------------------------------------
# 3.  Build a map: layer_idx -> effective_output_scale
#     For scaleless layers we will resolve later by propagation.
# ---------------------------------------------------------------------------
EPS = 1e-12   # tolerance for float comparison

def get_y_scale(idx):
    """Return the 'effective output scale' of a layer, or None."""
    p = all_params.get(idx, {})
    op = p.get("_op", "")

    if "y_scale" in p:
        return float(p["y_scale"])

    if op == "QuantizeLinear":
        # init[1] is the output scale
        return p["inits"].get(1)

    if op == "QLinearAdd":
        # output scale = init[6]
        return p["inits"].get(6)

    if op == "QLinearConcat":
        # output scale = init[0]
        return p["inits"].get(0)

    if op == "GraphOutput":
        # Not a producer in the forward graph
        return None

    # Scaleless layers (MaxPool, Resize, Transpose) -- propagate later
    return None

y_scales = {}  # idx -> float
for idx in sorted(folders):
    ys = get_y_scale(idx)
    if ys is not None:
        y_scales[idx] = ys

print(f"Layers with explicit y_scale: {len(y_scales)}")

# Propagate scales through scaleless (pass-through) layers.
# A scaleless layer inherits the y_scale of its predecessor.
PASSTHROUGH_OPS = {"MaxPool", "Resize", "Transpose"}

def _find_passthrough_source(idx):
    """Find the actual source layer for a passthrough layer by shape matching."""
    target_shape = input_shapes.get(idx)
    if target_shape is not None:
        for prev in range(idx - 1, -1, -1):
            if prev in output_shapes and output_shapes[prev] == target_shape:
                return prev
    return idx - 1 if idx > 0 else None

def propagate_passthrough():
    """For each scaleless layer, find its actual source layer (by shape match)
    and inherit that layer's y_scale."""
    for idx in sorted(folders):
        op = all_params[idx]["_op"]
        if op not in PASSTHROUGH_OPS:
            continue
        # Find the actual source layer by shape
        src = _find_passthrough_source(idx)
        if src is not None and src in y_scales:
            y_scales[idx] = y_scales[src]
        else:
            # Fallback: walk backwards to any scaled layer
            prev = idx - 1
            while prev >= 0:
                if prev in y_scales:
                    y_scales[idx] = y_scales[prev]
                    break
                prev -= 1

propagate_passthrough()
print(f"Layers with y_scale after propagation: {len(y_scales)}")

# ---------------------------------------------------------------------------
# 4.  Build inverted index:  scale_value -> list of layer indices
# ---------------------------------------------------------------------------
scale_to_layers = defaultdict(list)
for idx, sc in sorted(y_scales.items()):
    scale_to_layers[round(sc, 10)].append(idx)

def find_layers_by_scale(target_scale, before_idx=None):
    """Find all layer indices whose y_scale matches target_scale."""
    key = round(target_scale, 10)
    candidates = scale_to_layers.get(key, [])
    if before_idx is not None:
        candidates = [c for c in candidates if c < before_idx]
    return candidates

# ---------------------------------------------------------------------------
# 5.  For each layer (5..262) determine input_a (and input_b if applicable)
# ---------------------------------------------------------------------------
graph = {}

# Helper: for a given target scale, find the best match layer
def best_match(target_scale, layer_idx, role="primary"):
    """
    Find the layer whose y_scale matches *target_scale* and is < layer_idx.
    For 'primary' role prefer the closest preceding layer.
    For 'skip' role prefer an earlier layer (not the closest).
    """
    candidates = find_layers_by_scale(target_scale, before_idx=layer_idx)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    # Multiple candidates -- sort by distance
    candidates.sort(key=lambda c: layer_idx - c)
    if role == "primary":
        return candidates[0]   # closest
    else:
        # skip connection: still return closest unless there's a reason not to
        return candidates[0]

def resolve_simple_layer(idx):
    """For Conv / LeakyRelu / layers with x_scale: match x_scale -> y_scale."""
    p = all_params[idx]
    if "x_scale" not in p:
        return None
    x_sc = float(p["x_scale"])
    return best_match(x_sc, idx, role="primary")

def resolve_passthrough(idx):
    """MaxPool / Resize / Transpose: find the preceding layer whose output shape
    matches this layer's input shape.  Falls back to idx-1 if shapes are not
    available or no match is found."""
    return _find_passthrough_source(idx)

def _read_activation_sample(filepath, n_values=50):
    """Read the first n_values from an activation file for comparison."""
    try:
        values = []
        with open(filepath, "r") as f:
            for line in f:
                if line[0].isdigit() or line[0] == '-':
                    for tok in line.split():
                        try:
                            values.append(float(tok))
                        except ValueError:
                            pass
                        if len(values) >= n_values:
                            return values
        return values
    except FileNotFoundError:
        return []

def _find_maxpool_source(idx):
    """Find the true source for a MaxPool layer by comparing activation data.
    In SPP architecture, multiple MaxPool layers share the same input."""
    target_shape = input_shapes.get(idx)
    if target_shape is None:
        return idx - 1

    # Read this layer's input activation sample
    folder = folders[idx][1]
    my_input = _read_activation_sample(folder / "input_activation.txt")
    if not my_input:
        return _find_passthrough_source(idx)

    # Search backwards for a layer whose output activation matches
    for prev in range(idx - 1, max(idx - 20, -1), -1):
        if prev not in folders:
            continue
        if output_shapes.get(prev) != target_shape:
            continue
        prev_folder = folders[prev][1]
        prev_output = _read_activation_sample(prev_folder / "output_activation.txt")
        if prev_output and prev_output == my_input:
            return prev

    # Fallback to shape-based matching
    return _find_passthrough_source(idx)

def resolve_add(idx):
    """QLinearAdd: init[1] = first input scale, init[4] = second input scale."""
    p = all_params[idx]
    inits = p["inits"]
    sc_a = inits.get(1)  # first input scale
    sc_b = inits.get(4)  # second input scale

    input_a = best_match(sc_a, idx) if sc_a is not None else None
    input_b = best_match(sc_b, idx) if sc_b is not None else None

    # If both resolved to the same layer, we need to disambiguate.
    # In YOLOv4 residual blocks the pattern is:
    #   ... -> LeakyRelu(A) -> Conv -> LeakyRelu(B) -> Conv -> LeakyRelu(C) -> Add(A+C)
    # So one of A,C feeds input_a and the other feeds input_b.
    if input_a is not None and input_b is not None and input_a == input_b:
        # Find all candidates for each
        cands_a = find_layers_by_scale(sc_a, before_idx=idx)
        cands_b = find_layers_by_scale(sc_b, before_idx=idx)
        # Prefer closest for input_a (usually the path that just went through conv blocks)
        # and second-closest for input_b (the skip)
        if len(cands_a) >= 2:
            cands_a.sort(key=lambda c: idx - c)
            input_a = cands_a[0]
            input_b = cands_a[1] if cands_a[1] != input_a else cands_a[0]

    return input_a, input_b

def resolve_concat(idx):
    """QLinearConcat: init[3] = first input scale, init[6] = second input scale.
    For 4-input concat (SPP): init[3], init[6], init[9], init[12]."""
    p = all_params[idx]
    inits = p["inits"]

    # Detect number of inputs from init keys
    # 2-input: has init[3], init[6] but not init[9]
    # 4-input: has init[3], init[6], init[9], init[12]
    has_4_inputs = 9 in inits

    sc_a = inits.get(3)
    sc_b = inits.get(6)

    input_a = best_match(sc_a, idx) if sc_a is not None else None
    input_b = best_match(sc_b, idx) if sc_b is not None else None

    # Disambiguate if same
    if input_a is not None and input_b is not None and input_a == input_b:
        cands_a = find_layers_by_scale(sc_a, before_idx=idx)
        cands_b = find_layers_by_scale(sc_b, before_idx=idx)
        if len(cands_a) >= 2:
            cands_a.sort(key=lambda c: idx - c)
            input_a = cands_a[0]
        if len(cands_b) >= 1:
            cands_b_filtered = [c for c in cands_b if c != input_a]
            if cands_b_filtered:
                cands_b_filtered.sort(key=lambda c: idx - c)
                input_b = cands_b_filtered[0]

    result = {"input_a": input_a, "input_b": input_b}

    if has_4_inputs:
        sc_c = inits.get(9)
        sc_d = inits.get(12)
        input_c = best_match(sc_c, idx) if sc_c is not None else None
        input_d = best_match(sc_d, idx) if sc_d is not None else None

        # For SPP (layer 190), all 4 inputs come from the same layer (186)
        # through different MaxPool paths (187, 188, 189) plus direct.
        # The scales are all the same. We need to assign:
        # input_a = 186 (direct), input_b = 187, input_c = 188, input_d = 189
        # All have the same scale, so we pick the 4 closest preceding layers.
        all_scales = [sc_a, sc_b, sc_c, sc_d]
        if all(abs(s - all_scales[0]) < EPS for s in all_scales):
            # All same scale -- assign the 4 closest preceding layers
            cands = find_layers_by_scale(sc_a, before_idx=idx)
            cands.sort(key=lambda c: idx - c)
            inputs = cands[:4]
            while len(inputs) < 4:
                inputs.append(None)
            # Closest first
            result["input_a"] = inputs[0]
            result["input_b"] = inputs[1]
            result["input_c"] = inputs[2]
            result["input_d"] = inputs[3]
        else:
            result["input_c"] = input_c
            result["input_d"] = input_d

    return result

# Process all layers from 3 to 262
# (layers 0-2 are GraphOutput -- they consume from earlier layers but
#  we focus on the forward computation graph 3->262)
for idx in range(3, 263):
    if idx not in all_params:
        continue

    op = all_params[idx]["_op"]
    entry = {"input_a": None, "input_b": None}

    # Layer 3 (Transpose) is the network input -- no predecessor in the graph
    if idx == 3:
        entry["input_a"] = "graph_input"
        graph[str(idx)] = entry
        continue

    if op in PASSTHROUGH_OPS:
        # For SPP MaxPool layers (187, 188, 189): all three take input from
        # layer 186 in parallel (different kernel sizes on same data).
        # Shape matching alone cannot distinguish them since all have the
        # same input/output shapes.  We hardcode this known architecture
        # pattern: when consecutive MaxPool layers share the same input shape
        # and the same source layer produces that shape, they all feed from
        # that single source.
        if op == "MaxPool":
            # Find the actual source by comparing activation data headers
            # (min/max/mean/std) which differ between layers.
            src = _find_maxpool_source(idx)
            entry["input_a"] = src if src is not None else resolve_passthrough(idx)
        else:
            entry["input_a"] = resolve_passthrough(idx)

    elif op in ("QLinearConv", "QLinearLeakyRelu"):
        entry["input_a"] = resolve_simple_layer(idx)

    elif op == "QuantizeLinear":
        # Layer 4: takes from Transpose (layer 3) which takes from raw input
        entry["input_a"] = resolve_passthrough(idx)

    elif op == "QLinearAdd":
        a, b = resolve_add(idx)
        entry["input_a"] = a
        entry["input_b"] = b

    elif op == "QLinearConcat":
        result = resolve_concat(idx)
        entry.update(result)

    else:
        # Unknown op -- try x_scale matching, fall back to predecessor
        src = resolve_simple_layer(idx)
        if src is None:
            src = resolve_passthrough(idx)
        entry["input_a"] = src

    graph[str(idx)] = entry

# Also add GraphOutput layers (0-2) for completeness.
# GraphOutput layers consume from Transpose layers whose output shape matches
# the GraphOutput's input shape.
for idx in [0, 1, 2]:
    target_shape = input_shapes.get(idx)
    src = None
    if target_shape is not None:
        # Find the layer whose output matches this GraphOutput's input shape
        for prev in range(262, -1, -1):
            if prev in output_shapes and output_shapes[prev] == target_shape:
                src = prev
                break
    if src is None:
        # Fallback: match by scale
        p = all_params.get(idx, {})
        sc = p.get("inits", {}).get(1)
        src = best_match(sc, 263) if sc is not None else None
    graph[str(idx)] = {"input_a": src, "input_b": None}

# ---------------------------------------------------------------------------
# 6.  Validate & fix: check that every layer 5-262 has input_a assigned
# ---------------------------------------------------------------------------
missing = []
for idx in range(5, 263):
    key = str(idx)
    if key not in graph:
        missing.append(idx)
        continue
    if graph[key]["input_a"] is None:
        missing.append(idx)

if missing:
    print(f"\nWARNING: {len(missing)} layers have no input_a: {missing}")
    # Try to fix by data comparison (read activation files)
    for idx in missing:
        if str(idx) in graph and graph[str(idx)]["input_a"] is not None:
            continue
        # Default: assume previous layer
        print(f"  Fixing layer {idx} -> assuming input from {idx-1}")
        if str(idx) not in graph:
            graph[str(idx)] = {"input_a": idx - 1, "input_b": None}
        else:
            graph[str(idx)]["input_a"] = idx - 1
else:
    print("\nAll layers 5-262 have input_a assigned.")

# ---------------------------------------------------------------------------
# 7.  Save JSON
# ---------------------------------------------------------------------------
# Sort by integer key
sorted_graph = dict(sorted(graph.items(), key=lambda kv: int(kv[0])))
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(sorted_graph, f, indent=2)
print(f"\nSaved connectivity graph to {OUT_JSON}")

# ---------------------------------------------------------------------------
# 8.  Statistics & Verification
# ---------------------------------------------------------------------------
two_input = 0
four_input = 0
one_input = 0
for key, val in sorted_graph.items():
    idx = int(key)
    if idx < 3:
        continue
    if "input_d" in val and val.get("input_d") is not None:
        four_input += 1
    elif val.get("input_b") is not None:
        two_input += 1
    else:
        one_input += 1

print(f"\nStatistics (layers 3-262):")
print(f"  1-input layers: {one_input}")
print(f"  2-input layers: {two_input}")
print(f"  4-input layers: {four_input}")
print(f"  Total:          {one_input + two_input + four_input}")

# Verify Add layers have 2 inputs
add_layers = [idx for idx, (op, _) in folders.items() if op == "QLinearAdd"]
concat_layers = [idx for idx, (op, _) in folders.items() if op == "QLinearConcat"]
print(f"\n  QLinearAdd layers:    {len(add_layers)}")
print(f"  QLinearConcat layers: {len(concat_layers)}")

add_with_2 = sum(1 for idx in add_layers if graph.get(str(idx), {}).get("input_b") is not None)
concat_with_2 = sum(1 for idx in concat_layers
                     if graph.get(str(idx), {}).get("input_b") is not None)
print(f"  Add layers with 2 inputs:    {add_with_2}/{len(add_layers)}")
print(f"  Concat layers with 2+ inputs: {concat_with_2}/{len(concat_layers)}")

# ---------------------------------------------------------------------------
# 9.  Print connectivity for requested layers
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("CONNECTIVITY -- First 25 layers (3-27)")
print("="*70)
for idx in range(0, 28):
    key = str(idx)
    if key in sorted_graph:
        op = all_params.get(idx, {}).get("_op", "?")
        e = sorted_graph[key]
        parts = [f"input_a={e['input_a']}"]
        if e.get("input_b") is not None:
            parts.append(f"input_b={e['input_b']}")
        if e.get("input_c") is not None:
            parts.append(f"input_c={e['input_c']}")
        if e.get("input_d") is not None:
            parts.append(f"input_d={e['input_d']}")
        print(f"  Layer {idx:3d} ({op:25s})  {', '.join(parts)}")

print("\n" + "="*70)
print("CONNECTIVITY -- Key layers")
print("="*70)
key_layers = [17, 20, 33, 38, 41, 54, 92, 145, 178, 187, 188, 189, 190,
              199, 200, 213, 214, 229, 230, 232, 246, 247, 248, 261, 262]
for idx in key_layers:
    key = str(idx)
    if key in sorted_graph:
        op = all_params.get(idx, {}).get("_op", "?")
        e = sorted_graph[key]
        parts = [f"input_a={e['input_a']}"]
        if e.get("input_b") is not None:
            parts.append(f"input_b={e['input_b']}")
        if e.get("input_c") is not None:
            parts.append(f"input_c={e['input_c']}")
        if e.get("input_d") is not None:
            parts.append(f"input_d={e['input_d']}")
        print(f"  Layer {idx:3d} ({op:25s})  {', '.join(parts)}")

# Print GraphOutput layers
print("\n" + "="*70)
print("GRAPH OUTPUTS (layers 0-2)")
print("="*70)
for idx in [0, 1, 2]:
    key = str(idx)
    e = sorted_graph[key]
    print(f"  Layer {idx} (GraphOutput)  input_a={e['input_a']}")
