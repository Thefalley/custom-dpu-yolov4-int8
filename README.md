# YOLOv4-416 INT8 DPU — ZedBoard XC7Z020

Custom INT8 DPU for deploying YOLOv4-416 on ZedBoard (Zynq-7000 XC7Z020).
All inference arithmetic is pure integer — zero floats in the FPGA data path.

## Status

- **Python simulation**: Complete. 258 layers, verified against ONNX Runtime golden.
  Produces correct bounding boxes on real images.
- **SystemVerilog RTL**: Core compute modules verified (220K+ values bit-exact).
  Conv + LeakyRelu + Add pipeline with DDR ping-pong working.
- **FPGA synthesis**: Not yet done. Pending Vivado integration.

## Quick Start

```bash
# Run full INT8 inference on test images (Python, ~10 min)
python scripts/infer_dpu_int8.py

# Run RTL simulation (requires Icarus Verilog)
iverilog -g2012 -o tb/out.vvp rtl/*.sv tb/tb_conv_engine_mini.sv
vvp tb/out.vvp
```

## Project Structure

```
workspace/
├── rtl/                    SystemVerilog modules
│   ├── mac_unit.sv         MAC: int9 × int8, 2-stage pipeline
│   ├── mac_array.sv        32 parallel MACs
│   ├── requantize.sv       multiply_shift: int32→int8, 4-stage pipeline
│   ├── leaky_relu.sv       QLinearLeakyRelu, 6-stage pipeline
│   ├── elem_add.sv         QLinearAdd, 6-stage pipeline
│   ├── maxpool_unit.sv     Max comparator
│   ├── conv_engine.sv      Autonomous Conv FSM with DDR load/compute/store
│   ├── dpu_core.sv         Top-level: Conv + LeakyRelu + Add
│   └── ddr_model.sv        DDR simulation model (1-cycle latency)
│
├── tb/                     Testbenches (all PASS)
├── scripts/                Python reference + tools
│   ├── numpy_ref.py        INT8 primitives (bit-exact reference)
│   ├── run_pipeline.py     Full 258-layer pipeline simulation
│   └── infer_dpu_int8.py   End-to-end inference with bounding boxes
│
├── results/
│   ├── auditoria_dpu_int8.md    Arithmetic audit (bit widths, DSP usage)
│   ├── decisiones_diseno.md     Design decisions log
│   ├── images_src/              Test images
│   └── dpu_detections/          Detection results (gitignored)
│
├── c_infer/                C inference code (ONNX Runtime)
├── models/                 ONNX models (gitignored)
└── compiler_output/        Layer configs for ARM runtime
```

## Key Numbers

| Metric | Value |
|--------|-------|
| Model | YOLOv4-416 INT8 (QLinearConv operators) |
| FPGA layers | 258 (110 Conv, 107 LeakyRelu, 23 Add, 10 Concat, 3 MaxPool, 2 Resize) |
| Total MACs/frame | 30 billion |
| DDR usage | ~76 MB of 512 MB |
| DSP48E1 usage | 36 of 80 (Conv only) |
| Pipeline latencies | MAC: 2 cycles, Requantize: 4, LeakyRelu: 6, Add: 6 |

## Design Decisions

See [decisiones_diseno.md](results/decisiones_diseno.md) for all tracked decisions.

## Regenerating Data

```bash
# Golden reference (~1.2 GB, requires ONNX Runtime + model)
python scripts/generate_golden.py

# Golden .mem files for SystemVerilog testbenches
python scripts/extract_sv_golden.py

# Pipeline CSV and graph connectivity
python scripts/gen_pipeline_csv.py
python scripts/build_graph.py
```
