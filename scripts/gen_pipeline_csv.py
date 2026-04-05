#!/usr/bin/env python3
"""
gen_pipeline_csv.py — Generate comprehensive CSV with ALL YOLOv4-416 INT8 layer data.

Parses every params.txt from workspace/results/golden/layer_NNN_OpType/
and computes memory traffic, MACs, and phase annotations.
"""

import os
import re
import csv
import sys

GOLDEN_DIR = r"C:\project\vitis-ai\workspace\results\golden"
OUTPUT_CSV = r"C:\project\vitis-ai\workspace\results\pipeline_layers.csv"

# ---------------------------------------------------------------------------
# parse_params (same as numpy_ref.py)
# ---------------------------------------------------------------------------
def parse_params(params_path):
    params = {}
    with open(params_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '===' in line or ':' not in line:
                continue
            m = re.match(r'init\[(\d+)\]\s+\S+\s*:\s*([-\d.eE+]+)', line)
            if m:
                params[f'init_{m.group(1)}'] = float(m.group(2))
                continue
            key, _, rest = line.partition(':')
            key = key.strip()
            val = rest.strip()
            if val.startswith('['):
                params[key] = list(map(int, re.findall(r'-?\d+', val)))
            else:
                try:
                    params[key] = float(val.split()[0])
                except ValueError:
                    params[key] = val
    return params


def shape_str(shape_list):
    """Convert [1, 3, 416, 416] -> '1,3,416,416'"""
    return ",".join(str(int(x)) for x in shape_list)


def main():
    # Discover all layer folders
    folders = []
    for name in os.listdir(GOLDEN_DIR):
        m = re.match(r'layer_(\d+)_(.+)', name)
        if m:
            idx = int(m.group(1))
            op = m.group(2)
            folders.append((idx, op, name))
    folders.sort(key=lambda x: x[0])

    print(f"Found {len(folders)} layer folders")

    rows = []

    for layer_idx, op_name, folder_name in folders:
        params_path = os.path.join(GOLDEN_DIR, folder_name, "params.txt")
        if not os.path.exists(params_path):
            print(f"  WARNING: no params.txt for {folder_name}")
            continue

        p = parse_params(params_path)
        op_type = p.get('op_type', op_name)

        # --- shapes ---
        in_shape = p.get('input_shape', [])
        out_shape = p.get('output_shape', [])
        w_shape = p.get('weight_shape', [])

        # Determine layout: layers 0-2 (GraphOutput) are NHWC,
        # layer 3 (Transpose NHWC->NCHW) has NHWC input / NCHW output,
        # output Transpose layers (232, 248, 262) have NCHW input / NHWC output.
        # All other layers (4+) are NCHW.
        #
        # For input shape:
        nhwc_input = (layer_idx <= 2) or (layer_idx == 3)
        # For output shape:
        nhwc_output = (layer_idx <= 2) or (layer_idx in (232, 248, 262))

        # Parse dimensions from input shape
        if len(in_shape) == 4:
            if nhwc_input:
                _, H_in, W_in, C_in = [int(x) for x in in_shape]
            else:
                _, C_in, H_in, W_in = [int(x) for x in in_shape]
        elif len(in_shape) == 3:
            C_in, H_in, W_in = [int(x) for x in in_shape]
        else:
            C_in, H_in, W_in = 0, 0, 0

        if len(out_shape) == 4:
            if nhwc_output:
                _, H_out, W_out, C_out = [int(x) for x in out_shape]
            else:
                _, C_out, H_out, W_out = [int(x) for x in out_shape]
        elif len(out_shape) == 3:
            C_out, H_out, W_out = [int(x) for x in out_shape]
        else:
            C_out, H_out, W_out = 0, 0, 0

        # --- kernel, stride, pads ---
        kernel_shape = p.get('kernel_shape', [])
        strides = p.get('strides', [])
        pads = p.get('pads', [])

        if isinstance(kernel_shape, list) and len(kernel_shape) == 2:
            KH, KW = int(kernel_shape[0]), int(kernel_shape[1])
            kernel_str = f"{KH}x{KW}"
        else:
            KH, KW = 0, 0
            kernel_str = ""

        if isinstance(strides, list) and len(strides) >= 1:
            stride_val = int(strides[0])
            stride_str = str(stride_val)
        else:
            stride_val = 0
            stride_str = ""

        if isinstance(pads, list) and len(pads) >= 1:
            pads_str = ",".join(str(int(x)) for x in pads)
        else:
            pads_str = ""

        # --- n_filters, weights_per_filter ---
        is_conv = (op_type == "QLinearConv")
        is_maxpool = (op_type == "MaxPool")
        is_resize = (op_type == "Resize")
        is_add = (op_type == "QLinearAdd")
        is_concat = (op_type == "QLinearConcat")
        is_leakyrelu = (op_type == "QLinearLeakyRelu")
        is_transpose = (op_type == "Transpose")
        is_graphout = (op_type == "GraphOutput")
        is_quantize = (op_type == "QuantizeLinear")

        if is_conv:
            n_filters = C_out  # weight_shape[0]
            weights_per_filter = C_in * KH * KW  # C_in * KH * KW
        else:
            n_filters = 0
            weights_per_filter = 0

        # --- memory bytes ---
        # Input activation bytes (INT8 = 1 byte per element)
        act_in_elems = 1
        for d in in_shape:
            act_in_elems *= int(d)
        # For GraphOutput layers 0-2 and QuantizeLinear, input might be float32
        # but we'll treat everything as int8 for the DPU pipeline view
        # Actually: layers 0-2 are GraphOutput (float32 output), layer 3 Transpose (float32),
        # layer 4 QuantizeLinear (float32 in -> int8 out)
        # For simplicity and as per instructions, just use element count * 1 byte for int8
        if layer_idx <= 4:
            # Pre-quantization layers use float32 (4 bytes)
            act_in_bytes = act_in_elems * 4
        else:
            act_in_bytes = act_in_elems  # INT8 = 1 byte

        # Second input for Add/Concat
        if is_add or is_concat:
            if layer_idx <= 4:
                act_in2_bytes = act_in_elems * 4
            else:
                act_in2_bytes = act_in_bytes  # same size as first input for Add; for Concat inputs may differ but instructions say act_in2 = act_in
        else:
            act_in2_bytes = 0

        # Weight bytes (INT8)
        if is_conv and len(w_shape) >= 1:
            w_elems = 1
            for d in w_shape:
                w_elems *= int(d)
            weights_bytes = w_elems  # int8 = 1 byte each
        else:
            weights_bytes = 0

        # Bias bytes (INT32 = 4 bytes per output channel for Conv)
        if is_conv:
            bias_bytes = C_out * 4
        else:
            bias_bytes = 0

        # Output activation bytes
        act_out_elems = 1
        for d in out_shape:
            act_out_elems *= int(d)

        if layer_idx <= 4:
            # layers 0-3: float32; layer 4: output is int8
            if layer_idx == 4:
                act_out_bytes = act_out_elems  # int8 output
            else:
                act_out_bytes = act_out_elems * 4  # float32
        else:
            act_out_bytes = act_out_elems  # INT8

        # --- memory traffic ---
        total_read_bytes = act_in_bytes + act_in2_bytes + weights_bytes + bias_bytes
        total_write_bytes = act_out_bytes
        total_memory_bytes = total_read_bytes + total_write_bytes

        # --- MACs ---
        if is_conv:
            mults_per_pixel = C_in * KH * KW
            total_mults = mults_per_pixel * H_out * W_out * C_out
        elif is_maxpool:
            mults_per_pixel = KH * KW  # comparisons
            total_mults = mults_per_pixel * H_out * W_out * C_out
        elif is_resize:
            mults_per_pixel = 0
            total_mults = 0
        else:
            mults_per_pixel = 0
            total_mults = 0

        # --- phase ---
        if layer_idx <= 4:
            phase = "ARM_pre"
        else:
            phase = "FPGA"
            # Annotate output Transpose layers
            if layer_idx in (232, 248, 262):
                phase = "FPGA (output Transpose)"

        # --- weight shape string ---
        w_shape_str = shape_str(w_shape) if w_shape else ""

        row = {
            'layer': layer_idx,
            'op_type': op_type,
            'in_shape': shape_str(in_shape) if in_shape else "",
            'out_shape': shape_str(out_shape) if out_shape else "",
            'w_shape': w_shape_str,
            'C_in': C_in,
            'H_in': H_in,
            'W_in': W_in,
            'C_out': C_out,
            'H_out': H_out,
            'W_out': W_out,
            'kernel': kernel_str,
            'stride': stride_str,
            'pads': pads_str,
            'n_filters': n_filters,
            'weights_per_filter': weights_per_filter,
            'act_in_bytes': act_in_bytes,
            'act_in2_bytes': act_in2_bytes,
            'weights_bytes': weights_bytes,
            'bias_bytes': bias_bytes,
            'act_out_bytes': act_out_bytes,
            'total_read_bytes': total_read_bytes,
            'total_write_bytes': total_write_bytes,
            'total_memory_bytes': total_memory_bytes,
            'mults_per_pixel': mults_per_pixel,
            'total_mults': total_mults,
            'phase': phase,
        }
        rows.append(row)

    # Sort by layer index
    rows.sort(key=lambda r: r['layer'])

    # Write CSV
    fieldnames = [
        'layer', 'op_type', 'in_shape', 'out_shape', 'w_shape',
        'C_in', 'H_in', 'W_in', 'C_out', 'H_out', 'W_out',
        'kernel', 'stride', 'pads', 'n_filters', 'weights_per_filter',
        'act_in_bytes', 'act_in2_bytes', 'weights_bytes', 'bias_bytes',
        'act_out_bytes', 'total_read_bytes', 'total_write_bytes',
        'total_memory_bytes', 'mults_per_pixel', 'total_mults', 'phase',
    ]

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV written to: {OUTPUT_CSV}")
    print(f"Total rows: {len(rows)}")

    # --- Summary stats ---
    total_weights = sum(r['weights_bytes'] for r in rows)
    total_memory = sum(r['total_memory_bytes'] for r in rows)
    total_macs = sum(r['total_mults'] for r in rows)

    max_mem_row = max(rows, key=lambda r: r['total_memory_bytes'])
    max_mac_row = max(rows, key=lambda r: r['total_mults'])

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total rows:            {len(rows)}")
    print(f"Total weights bytes:   {total_weights:,} ({total_weights/1024/1024:.2f} MB)")
    print(f"Total memory traffic:  {total_memory:,} ({total_memory/1024/1024:.2f} MB)")
    print(f"Total MACs:            {total_macs:,} ({total_macs/1e9:.3f} GMACs)")
    print(f"")
    print(f"Layer with most memory traffic:")
    print(f"  Layer {max_mem_row['layer']} ({max_mem_row['op_type']}): "
          f"{max_mem_row['total_memory_bytes']:,} bytes "
          f"({max_mem_row['total_memory_bytes']/1024/1024:.2f} MB)")
    print(f"")
    print(f"Layer with most MACs:")
    print(f"  Layer {max_mac_row['layer']} ({max_mac_row['op_type']}): "
          f"{max_mac_row['total_mults']:,} MACs "
          f"({max_mac_row['total_mults']/1e6:.1f} MMACs)")


if __name__ == '__main__':
    main()
