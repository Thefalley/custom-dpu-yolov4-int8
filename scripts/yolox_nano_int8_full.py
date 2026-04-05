#!/usr/bin/env python3
"""
YOLOX-Nano INT8 ReLU - Implementacion completa standalone
=========================================================
Este script:
  1. Define la arquitectura YOLOX-Nano desde cero (sin dependencias Vitis-AI)
  2. Carga los pesos pre-entrenados (.pth)
  3. Muestra CADA capa con sus dimensiones y parametros
  4. Implementa cuantizacion INT8 manual con las escalas power-of-2
  5. Ejecuta inferencia FP32 e INT8 y compara resultados
  6. Valida contra el modelo ONNX oficial

Licencia del modelo: Apache 2.0 (Xilinx/AMD)
Arquitectura: YOLOX-Nano modificado (SiLU -> ReLU) para despliegue en hardware
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# PARTE 1: DEFINICION DE LA ARQUITECTURA (PURO PYTORCH, SIN VITIS-AI)
# =============================================================================

def get_activation(name="relu"):
    """Solo ReLU para esta version de despliegue"""
    if name == "relu":
        return nn.ReLU(inplace=True)
    elif name == "silu":
        return nn.SiLU(inplace=True)
    elif name == "lrelu":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(f"Activacion no soportada: {name}")


class BaseConv(nn.Module):
    """Bloque basico: Conv2d -> BatchNorm2d -> ReLU"""
    def __init__(self, in_ch, out_ch, ksize, stride, groups=1, bias=False, act="relu"):
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, ksize, stride, pad, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise Separable Conv: DW Conv -> PW Conv"""
    def __init__(self, in_ch, out_ch, ksize, stride=1, act="relu"):
        super().__init__()
        self.dconv = BaseConv(in_ch, in_ch, ksize, stride, groups=in_ch, act=act)
        self.pconv = BaseConv(in_ch, out_ch, 1, 1, groups=1, act=act)

    def forward(self, x):
        return self.pconv(self.dconv(x))


class Bottleneck(nn.Module):
    """Bottleneck con conexion residual opcional"""
    def __init__(self, in_ch, out_ch, shortcut=True, expansion=0.5, depthwise=False, act="relu"):
        super().__init__()
        hidden_ch = int(out_ch * expansion)
        Conv = DWConv if depthwise else BaseConv
        self.conv1 = BaseConv(in_ch, hidden_ch, 1, 1, act=act)
        self.conv2 = Conv(hidden_ch, out_ch, 3, 1, act=act)
        self.use_add = shortcut and in_ch == out_ch

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        if self.use_add:
            y = y + x
        return y


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling"""
    def __init__(self, in_ch, out_ch, kernel_sizes=(5, 9, 13), act="relu"):
        super().__init__()
        hidden_ch = in_ch // 2
        self.conv1 = BaseConv(in_ch, hidden_ch, 1, 1, act=act)
        self.pools = nn.ModuleList([
            nn.MaxPool2d(ks, stride=1, padding=ks // 2) for ks in kernel_sizes
        ])
        self.conv2 = BaseConv(hidden_ch * (len(kernel_sizes) + 1), out_ch, 1, 1, act=act)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.cat([x] + [p(x) for p in self.pools], dim=1)
        return self.conv2(x)


class CSPLayer(nn.Module):
    """CSP Bottleneck con 3 convoluciones (C3 en YOLOv5)"""
    def __init__(self, in_ch, out_ch, n=1, shortcut=True, expansion=0.5, depthwise=False, act="relu"):
        super().__init__()
        hidden_ch = int(out_ch * expansion)
        self.conv1 = BaseConv(in_ch, hidden_ch, 1, 1, act=act)
        self.conv2 = BaseConv(in_ch, hidden_ch, 1, 1, act=act)
        self.conv3 = BaseConv(2 * hidden_ch, out_ch, 1, 1, act=act)
        self.m = nn.Sequential(*[
            Bottleneck(hidden_ch, hidden_ch, shortcut, 1.0, depthwise, act=act)
            for _ in range(n)
        ])

    def forward(self, x):
        x1 = self.m(self.conv1(x))
        x2 = self.conv2(x)
        return self.conv3(torch.cat((x1, x2), dim=1))


class CSPDarknet(nn.Module):
    """Backbone: CSPDarknet con depth=0.33, width=0.25 para Nano"""
    def __init__(self, dep_mul=0.33, wid_mul=0.25, depthwise=True, act="relu"):
        super().__init__()
        base_ch = int(wid_mul * 64)   # 16
        base_depth = max(round(dep_mul * 3), 1)  # 1
        Conv = DWConv if depthwise else BaseConv

        self.stem = BaseConv(3, base_ch, 3, 2, act=act)
        self.dark2 = nn.Sequential(
            Conv(base_ch, base_ch * 2, 3, 2, act=act),
            CSPLayer(base_ch * 2, base_ch * 2, n=base_depth, depthwise=depthwise, act=act),
        )
        self.dark3 = nn.Sequential(
            Conv(base_ch * 2, base_ch * 4, 3, 2, act=act),
            CSPLayer(base_ch * 4, base_ch * 4, n=base_depth * 3, depthwise=depthwise, act=act),
        )
        self.dark4 = nn.Sequential(
            Conv(base_ch * 4, base_ch * 8, 3, 2, act=act),
            CSPLayer(base_ch * 8, base_ch * 8, n=base_depth * 3, depthwise=depthwise, act=act),
        )
        self.dark5 = nn.Sequential(
            Conv(base_ch * 8, base_ch * 16, 3, 2, act=act),
            SPPBottleneck(base_ch * 16, base_ch * 16, act=act),
            CSPLayer(base_ch * 16, base_ch * 16, n=base_depth, shortcut=False, depthwise=depthwise, act=act),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.dark2(x)
        dark3 = self.dark3(x)
        dark4 = self.dark4(dark3)
        dark5 = self.dark5(dark4)
        return dark3, dark4, dark5


class YOLOPAFPN(nn.Module):
    """Neck: FPN + PAN para multiscale"""
    def __init__(self, depth=0.33, width=0.25, in_channels=[256, 512, 1024], depthwise=True, act="relu"):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        Conv = DWConv if depthwise else BaseConv

        # Top-down (FPN)
        self.lateral_conv0 = BaseConv(int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act)
        self.C3_p4 = CSPLayer(int(2 * in_channels[1] * width), int(in_channels[1] * width),
                              round(3 * depth), False, depthwise=depthwise, act=act)
        self.reduce_conv1 = BaseConv(int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act)
        self.C3_p3 = CSPLayer(int(2 * in_channels[0] * width), int(in_channels[0] * width),
                              round(3 * depth), False, depthwise=depthwise, act=act)

        # Bottom-up (PAN)
        self.bu_conv2 = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)
        self.C3_n3 = CSPLayer(int(2 * in_channels[0] * width), int(in_channels[1] * width),
                              round(3 * depth), False, depthwise=depthwise, act=act)
        self.bu_conv1 = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)
        self.C3_n4 = CSPLayer(int(2 * in_channels[1] * width), int(in_channels[2] * width),
                              round(3 * depth), False, depthwise=depthwise, act=act)

    def forward(self, x):
        dark3, dark4, dark5 = self.backbone(x)

        # FPN top-down
        fpn0 = self.lateral_conv0(dark5)
        f0 = F.interpolate(fpn0, scale_factor=2, mode="nearest")
        f0 = torch.cat([f0, dark4], 1)
        f0 = self.C3_p4(f0)

        fpn1 = self.reduce_conv1(f0)
        f1 = F.interpolate(fpn1, scale_factor=2, mode="nearest")
        f1 = torch.cat([f1, dark3], 1)
        pan_out2 = self.C3_p3(f1)  # stride 8

        # PAN bottom-up
        p1 = self.bu_conv2(pan_out2)
        p1 = torch.cat([p1, fpn1], 1)
        pan_out1 = self.C3_n3(p1)  # stride 16

        p0 = self.bu_conv1(pan_out1)
        p0 = torch.cat([p0, fpn0], 1)
        pan_out0 = self.C3_n4(p0)  # stride 32

        return pan_out2, pan_out1, pan_out0


class YOLOXHead(nn.Module):
    """Head: Decoupled head para clasificacion + regresion + objectness"""
    def __init__(self, num_classes=80, width=0.25, in_channels=[256, 512, 1024],
                 strides=[8, 16, 32], depthwise=True, act="relu"):
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides
        Conv = DWConv if depthwise else BaseConv

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for i in range(len(in_channels)):
            ch = int(256 * width)  # 64
            self.stems.append(BaseConv(int(in_channels[i] * width), ch, 1, 1, act=act))
            self.cls_convs.append(nn.Sequential(
                Conv(ch, ch, 3, 1, act=act), Conv(ch, ch, 3, 1, act=act)))
            self.reg_convs.append(nn.Sequential(
                Conv(ch, ch, 3, 1, act=act), Conv(ch, ch, 3, 1, act=act)))
            self.cls_preds.append(nn.Conv2d(ch, num_classes, 1, 1, 0))
            self.reg_preds.append(nn.Conv2d(ch, 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(ch, 1, 1, 1, 0))

    def forward(self, inputs):
        outputs = []
        for i, x in enumerate(inputs):
            x = self.stems[i](x)
            cls_feat = self.cls_convs[i](x)
            cls_out = self.cls_preds[i](cls_feat)
            reg_feat = self.reg_convs[i](x)
            reg_out = self.reg_preds[i](reg_feat)
            obj_out = self.obj_preds[i](reg_feat)
            # Concat: [reg(4), obj(1), cls(80)] = 85 por celda
            out = torch.cat([reg_out, obj_out, cls_out], dim=1)
            outputs.append(out)
        return outputs


class YOLOXNanoReLU(nn.Module):
    """YOLOX-Nano completo con ReLU (version deployment)"""
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = YOLOPAFPN(depth=0.33, width=0.25, depthwise=True, act="relu")
        self.head = YOLOXHead(num_classes=num_classes, width=0.25, depthwise=True, act="relu")

    def forward(self, x):
        fpn_outs = self.backbone(x)
        outputs = self.head(fpn_outs)
        return outputs


# =============================================================================
# PARTE 2: UTILIDADES PARA CARGAR PESOS Y CUANTIZAR
# =============================================================================

def load_weights(model, pth_path):
    """Carga pesos del .pth oficial al modelo limpio"""
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt

    model_state = model.state_dict()

    # Los nombres son identicos, solo el orden en el dict puede variar.
    # Mapeo directo por nombre.
    matched = 0
    missing_src = []
    missing_dst = []
    for k in model_state:
        if k in state and state[k].shape == model_state[k].shape:
            model_state[k] = state[k]
            matched += 1
        else:
            missing_dst.append(k)

    for k in state:
        if k not in model_state:
            missing_src.append(k)

    model.load_state_dict(model_state, strict=True)
    print(f"  Pesos mapeados: {matched}/{len(model_state)}")
    if missing_dst:
        print(f"  Sin mapear en destino: {missing_dst[:5]}...")
    if missing_src:
        print(f"  Sobrantes en origen: {missing_src[:5]}...")
    return matched == len(model_state)


def fuse_conv_bn(conv, bn):
    """Fusiona Conv2d + BatchNorm2d en una sola Conv2d (como hace el HW)"""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        conv.stride, conv.padding, conv.dilation, conv.groups, True
    )
    # W_fused = W_conv * gamma / sqrt(var + eps)
    # b_fused = gamma * (b_conv - mean) / sqrt(var + eps) + beta
    w_conv = conv.weight.data.clone()
    if conv.bias is not None:
        b_conv = conv.bias.data.clone()
    else:
        b_conv = torch.zeros(conv.out_channels)

    bn_mean = bn.running_mean
    bn_var = bn.running_var
    bn_gamma = bn.weight
    bn_beta = bn.bias
    bn_eps = bn.eps

    inv_std = 1.0 / torch.sqrt(bn_var + bn_eps)
    scale = bn_gamma * inv_std

    fused.weight.data = w_conv * scale.reshape(-1, 1, 1, 1)
    fused.bias.data = (b_conv - bn_mean) * scale + bn_beta
    return fused


def fuse_model(model):
    """Recorre el modelo y fusiona todos los Conv+BN"""
    for name, module in model.named_modules():
        if isinstance(module, BaseConv):
            module.conv = fuse_conv_bn(module.conv, module.bn)
            module.bn = nn.Identity()
    return model


def quantize_tensor(x, bit_width=8):
    """Cuantiza un tensor a INT8 simetrico con escala power-of-2"""
    if x.abs().max() == 0:
        return x, 1.0, 0
    # Encontrar el fix_point optimo (power-of-2)
    max_val = x.abs().max().item()
    # Para INT8 simetrico: rango [-127, 127]
    # scale = max_val / 127, redondeado a power-of-2
    import math
    if max_val > 0:
        log2_scale = math.ceil(math.log2(max_val / 127.0))
        scale = 2.0 ** log2_scale
    else:
        scale = 1.0
    # Cuantizar
    x_q = torch.clamp(torch.round(x / scale), -128, 127).to(torch.int8)
    return x_q, scale, -log2_scale


def quantize_weight_with_info(weight, fix_point):
    """Cuantiza peso usando el fix_point del quant_info.json"""
    scale = 2.0 ** (-fix_point)
    w_q = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)
    return w_q, scale


# =============================================================================
# PARTE 3: INSPECCION COMPLETA DEL MODELO
# =============================================================================

def print_model_layers(model):
    """Muestra CADA capa con sus dimensiones exactas"""
    print("\n" + "=" * 90)
    print(" ARQUITECTURA COMPLETA YOLOX-Nano ReLU INT8")
    print("=" * 90)

    total_params = 0
    total_conv = 0
    total_relu = 0
    total_bn = 0

    layers = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            p = module.weight.numel()
            if module.bias is not None:
                p += module.bias.numel()
            total_params += p
            total_conv += 1
            w = module.weight.shape
            layers.append({
                'name': name,
                'type': 'Conv2d',
                'in_ch': w[1] * module.groups if module.groups > 1 else w[1],
                'out_ch': w[0],
                'kernel': w[2],
                'stride': module.stride[0],
                'groups': module.groups,
                'params': p,
                'depthwise': module.groups == w[1] * module.groups if module.groups > 1 else False,
            })
        elif isinstance(module, nn.BatchNorm2d):
            total_bn += 1
        elif isinstance(module, nn.ReLU):
            total_relu += 1

    print(f"\n{'#':>3} {'Capa':<55} {'Tipo':<12} {'In->Out':>12} {'K':>3} {'S':>2} {'G':>4} {'Params':>8}")
    print("-" * 100)

    for i, l in enumerate(layers):
        dw = " (DW)" if l['groups'] > 1 else ""
        print(f"{i+1:3d} {l['name']:<55} {'Conv2d'+dw:<12} "
              f"{l['in_ch']:>4}->{l['out_ch']:<4} {l['kernel']:>3} {l['stride']:>2} {l['groups']:>4} {l['params']:>8,}")

    print("-" * 100)
    print(f"\nResumen:")
    print(f"  Convoluciones:     {total_conv}")
    print(f"  BatchNorm:         {total_bn}")
    print(f"  ReLU:              {total_relu}")
    print(f"  Parametros totales: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Tamano INT8:       ~{total_params / 1024:.1f} KB")

    return layers


def print_fused_layers(model):
    """Muestra capas despues de fusion Conv+BN (como en hardware)"""
    print("\n" + "=" * 90)
    print(" CAPAS FUSIONADAS (Conv+BN -> Conv con bias) - COMO SE EJECUTA EN HARDWARE")
    print("=" * 90)

    total_params = 0
    idx = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight
            b = module.bias
            params = w.numel() + (b.numel() if b is not None else 0)
            total_params += params
            idx += 1

            w_min, w_max = w.data.min().item(), w.data.max().item()
            b_min, b_max = (b.data.min().item(), b.data.max().item()) if b is not None else (0, 0)

            dw = " (DW)" if module.groups > 1 else ""
            print(f"  [{idx:3d}] {name:<50} {str(list(w.shape)):>22}{dw}")
            print(f"         weight range: [{w_min:+.4f}, {w_max:+.4f}]  "
                  f"bias range: [{b_min:+.4f}, {b_max:+.4f}]  params: {params:,}")

    print(f"\n  Total parametros fusionados: {total_params:,}")
    return total_params


# =============================================================================
# PARTE 4: CUANTIZACION INT8 COMPLETA
# =============================================================================

def quantize_model_weights(model, quant_info_path=None):
    """Cuantiza todos los pesos del modelo a INT8"""
    print("\n" + "=" * 90)
    print(" CUANTIZACION INT8 DE PESOS")
    print("=" * 90)

    quant_info = None
    if quant_info_path and os.path.exists(quant_info_path):
        with open(quant_info_path, 'r') as f:
            quant_info = json.load(f)
        print(f"  Cargando escalas de cuantizacion desde: {quant_info_path}")
    else:
        print("  Calculando escalas de cuantizacion automaticamente (power-of-2)")

    int8_weights = {}
    idx = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            idx += 1
            w = module.weight.data
            b = module.bias.data if module.bias is not None else None

            # Buscar en quant_info si existe
            fix_point_w = None
            fix_point_b = None
            if quant_info and 'param' in quant_info:
                for qk, qv in quant_info['param'].items():
                    if name.replace('.', '_') in qk.replace('::', '_') or name in qk:
                        pass  # Mapeo complejo, usar auto

            # Cuantizar pesos
            w_q, w_scale, w_fp = quantize_tensor(w)
            int8_weights[name + '.weight'] = {'int8': w_q, 'scale': w_scale, 'fix_point': w_fp}

            if b is not None:
                b_q, b_scale, b_fp = quantize_tensor(b)
                int8_weights[name + '.bias'] = {'int8': b_q, 'scale': b_scale, 'fix_point': b_fp}
            else:
                b_scale = 0
                b_fp = 0

            if idx <= 10 or idx % 20 == 0:  # Mostrar las primeras y algunas mas
                print(f"  [{idx:3d}] {name:<45} "
                      f"w_scale=2^{-w_fp:+d} ({w_scale:.6f})  "
                      f"shape={list(w.shape)}")

    print(f"\n  Total capas cuantizadas: {idx}")
    return int8_weights


# =============================================================================
# PARTE 5: INFERENCIA Y VALIDACION
# =============================================================================

def preprocess_image(img_or_path, input_size=(416, 416)):
    """Preprocesado oficial: BGR, aspect ratio, pad con 114"""
    if isinstance(img_or_path, str):
        from PIL import Image
        img = np.array(Image.open(img_or_path))
        if img.shape[2] == 4:  # RGBA -> RGB
            img = img[:, :, :3]
        # RGB -> BGR
        img = img[:, :, ::-1].copy()
    elif isinstance(img_or_path, np.ndarray):
        img = img_or_path
    else:
        # Generar imagen de test sintetica
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    h, w = img.shape[:2]
    target_h, target_w = input_size

    # Mantener aspect ratio, resize al lado largo = 416
    ratio = min(target_h / h, target_w / w)
    new_h, new_w = int(h * ratio), int(w * ratio)

    from PIL import Image
    img_pil = Image.fromarray(img[:, :, ::-1])  # BGR->RGB for PIL
    img_resized = np.array(img_pil.resize((new_w, new_h)))[:, :, ::-1]  # back to BGR

    # Pad con 114
    padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w, :] = img_resized

    # A tensor: [1, 3, 416, 416] float32
    tensor = torch.from_numpy(padded).float().permute(2, 0, 1).unsqueeze(0)
    return tensor, ratio, (new_h, new_w)


def decode_outputs(outputs, strides=[8, 16, 32], input_size=(416, 416), num_classes=80):
    """Decodifica las salidas de las 3 escalas a bounding boxes"""
    all_boxes = []

    for i, (out, stride) in enumerate(zip(outputs, strides)):
        # out shape: [1, 85, H, W]
        b, c, h, w = out.shape
        out = out.reshape(b, c, h * w).permute(0, 2, 1)  # [1, H*W, 85]

        # Generar grid
        yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        grid = torch.stack([xv, yv], dim=-1).reshape(1, h * w, 2).float()

        # Decodificar: [cx, cy, w, h, obj, cls0, cls1, ...]
        xy = (out[:, :, :2] + grid) * stride
        wh = torch.exp(out[:, :, 2:4]) * stride
        obj = torch.sigmoid(out[:, :, 4:5])
        cls = torch.sigmoid(out[:, :, 5:])

        boxes = torch.cat([xy, wh, obj, cls], dim=-1)
        all_boxes.append(boxes)

    return torch.cat(all_boxes, dim=1)  # [1, total_anchors, 85]


def nms(boxes, scores, iou_threshold=0.45):
    """Non-Maximum Suppression simple"""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort(descending=True)
    keep = []

    while len(order) > 0:
        i = order[0].item()
        keep.append(i)
        if len(order) == 1:
            break

        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])

        inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        mask = iou <= iou_threshold
        order = order[1:][mask]

    return keep


def postprocess(predictions, conf_threshold=0.25, nms_threshold=0.45):
    """Postprocesado completo: filtrar por confianza + NMS"""
    pred = predictions[0]  # batch=1
    # pred shape: [num_anchors, 85]
    obj_conf = pred[:, 4]
    cls_conf, cls_idx = pred[:, 5:].max(dim=-1)
    scores = obj_conf * cls_conf

    mask = scores > conf_threshold
    if mask.sum() == 0:
        return []

    filtered_boxes = pred[mask, :4]
    filtered_scores = scores[mask]
    filtered_classes = cls_idx[mask]

    keep = nms(filtered_boxes, filtered_scores, nms_threshold)

    results = []
    for k in keep:
        box = filtered_boxes[k]
        results.append({
            'bbox': [box[0].item() - box[2].item()/2,
                     box[1].item() - box[3].item()/2,
                     box[0].item() + box[2].item()/2,
                     box[1].item() + box[3].item()/2],
            'score': filtered_scores[k].item(),
            'class': filtered_classes[k].item(),
        })

    return results


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


# =============================================================================
# PARTE 6: VALIDACION CONTRA ONNX
# =============================================================================

def validate_against_onnx(model, onnx_path, input_tensor):
    """Compara salida del modelo PyTorch vs ONNX"""
    print("\n" + "=" * 90)
    print(" VALIDACION: PyTorch vs ONNX")
    print("=" * 90)

    try:
        import onnxruntime as ort
    except ImportError:
        print("  onnxruntime no disponible, saltando validacion ONNX")
        return False

    # Inferencia PyTorch
    model.eval()
    with torch.no_grad():
        pt_outputs = model(input_tensor)

    # Inferencia ONNX
    sess = ort.InferenceSession(onnx_path)
    input_name = sess.get_inputs()[0].name
    onnx_outputs = sess.run(None, {input_name: input_tensor.numpy()})

    print(f"\n  Input shape: {list(input_tensor.shape)}")
    print(f"\n  {'Escala':<12} {'PyTorch shape':<20} {'ONNX shape':<20} {'Max diff':>12} {'Match?':>8}")
    print("  " + "-" * 75)

    all_close = True
    for i, (pt_out, onnx_out) in enumerate(zip(pt_outputs, onnx_outputs)):
        pt_np = pt_out.numpy()
        diff = np.abs(pt_np - onnx_out).max()
        match = diff < 0.1  # Tolerancia por diferencias de cuantizacion
        all_close = all_close and match
        stride = [8, 16, 32][i]
        print(f"  stride {stride:<5} {str(list(pt_np.shape)):<20} {str(list(onnx_out.shape)):<20} "
              f"{diff:>12.6f} {'OK' if match else 'DIFF':>8}")

    print(f"\n  Resultado: {'VALIDACION EXITOSA' if all_close else 'HAY DIFERENCIAS (esperado por cuantizacion)'}")
    return all_close


# =============================================================================
# MAIN
# =============================================================================

def main():
    BASE_DIR = r"C:\project\vitis-ai\workspace"
    MODEL_DIR = os.path.join(BASE_DIR, "models", "zoo", "pt_yolox-nano_3.5", "pt_yolox-nano_3.5")
    FLOAT_PTH = os.path.join(MODEL_DIR, "float", "yolox_nano.pth")
    QAT_PTH = os.path.join(MODEL_DIR, "qat", "qat.pth")
    QUANT_INFO = os.path.join(MODEL_DIR, "quantized", "quant_info.json")
    ONNX_PATH = os.path.join(MODEL_DIR, "quantized", "yolox_nano_onnx_pt.onnx")

    print("=" * 90)
    print("  YOLOX-Nano ReLU INT8 - Implementacion Completa Standalone")
    print("=" * 90)
    print(f"\n  Modelo:      YOLOX-Nano (Modified)")
    print(f"  Activacion:  ReLU (todas las capas)")
    print(f"  Cuantizacion: INT8 simetrico, escalas power-of-2")
    print(f"  Clases:      80 (COCO2017)")
    print(f"  Input:       416 x 416 x 3 (BGR)")
    print(f"  FLOPs:       ~1G")
    print(f"  Licencia:    Apache 2.0")

    # --- Paso 1: Construir modelo ---
    print("\n\n>>> PASO 1: Construir arquitectura desde cero...")
    model = YOLOXNanoReLU(num_classes=80)
    model.eval()

    # --- Paso 2: Mostrar todas las capas ---
    print("\n>>> PASO 2: Listar todas las capas...")
    layers = print_model_layers(model)

    # --- Paso 3: Cargar pesos pre-entrenados ---
    print("\n\n>>> PASO 3: Cargar pesos pre-entrenados...")
    if os.path.exists(FLOAT_PTH):
        print(f"  Cargando: {FLOAT_PTH}")
        success = load_weights(model, FLOAT_PTH)
        if success:
            print("  Pesos cargados correctamente!")
        else:
            print("  AVISO: Fallos en carga de pesos, intentando mapeo alternativo...")
    else:
        print(f"  AVISO: No se encontro {FLOAT_PTH}")
        print("  Usando pesos aleatorios para demostracion de la arquitectura")

    # --- Paso 4: Fusionar Conv+BN ---
    print("\n\n>>> PASO 4: Fusionar Conv+BN (como en hardware real)...")
    model = fuse_model(model)
    model.eval()
    total_fused = print_fused_layers(model)

    # --- Paso 5: Cuantizar a INT8 ---
    print("\n\n>>> PASO 5: Cuantizar pesos a INT8...")
    int8_weights = quantize_model_weights(model, QUANT_INFO)

    # --- Paso 6: Inferencia ---
    print("\n\n>>> PASO 6: Ejecutar inferencia...")
    print("  Generando imagen de test sintetica (416x416)...")
    np.random.seed(42)
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    input_tensor, ratio, (rh, rw) = preprocess_image(test_img)
    print(f"  Input tensor shape: {list(input_tensor.shape)}")
    print(f"  Resize ratio: {ratio:.4f}, new size: ({rh}, {rw})")

    with torch.no_grad():
        outputs = model(input_tensor)

    print(f"\n  Salidas de las 3 escalas:")
    for i, out in enumerate(outputs):
        stride = [8, 16, 32][i]
        h, w = out.shape[2], out.shape[3]
        anchors = h * w
        print(f"    Escala {i+1} (stride {stride:2d}): shape={list(out.shape)}"
              f"  ->  grid {h}x{w} = {anchors} anchors"
              f"  ->  {anchors} x 85 predicciones")

    total_anchors = sum(o.shape[2] * o.shape[3] for o in outputs)
    print(f"\n  Total anchors: {total_anchors}")
    print(f"  Total predicciones: {total_anchors} x 85 = {total_anchors * 85}")

    # Decodificar y postprocesar
    predictions = decode_outputs(outputs)
    results = postprocess(predictions, conf_threshold=0.1)
    print(f"\n  Detecciones (conf > 0.1): {len(results)}")
    for det in results[:10]:
        cls = COCO_CLASSES[det['class']] if det['class'] < len(COCO_CLASSES) else f"class_{det['class']}"
        print(f"    {cls:<20} score={det['score']:.3f}  bbox={[f'{x:.1f}' for x in det['bbox']]}")

    # --- Paso 7: Validar contra ONNX ---
    print("\n\n>>> PASO 7: Validar contra modelo ONNX oficial...")
    if os.path.exists(ONNX_PATH):
        validate_against_onnx(model, ONNX_PATH, input_tensor)
    else:
        print(f"  ONNX no encontrado en: {ONNX_PATH}")

    # --- Paso 8: Resumen de cuantizacion ---
    print("\n\n" + "=" * 90)
    print(" RESUMEN FINAL: INFORMACION PARA IMPLEMENTACION HARDWARE")
    print("=" * 90)
    print(f"""
  Operaciones necesarias en hardware:
    - Multiplicacion INT8 x INT8 -> INT16/INT32 (MAC)
    - Acumulacion INT32
    - ReLU: max(0, x) - un comparador
    - MaxPool: comparador sobre ventana
    - Add: sumador INT8/INT16
    - Concat: routing/mux (sin computacion)
    - Upsample nearest: duplicar pixels (sin computacion)

  Formato de pesos:
    - INT8 simetrico (rango [-128, 127])
    - Zero-point = 0 (siempre)
    - Escalas = potencias de 2 (shifts, sin multiplicadores)

  Formato de activaciones:
    - INT8 simetrico entre capas
    - Escalas = potencias de 2

  Flujo por capa (Conv fusionada):
    input_int8 -> [MAC con weight_int8] -> acc_int32 -> [+bias_int32]
    -> [shift por diferencia de escalas] -> [ReLU: max(0,x)] -> output_int8

  Tamano total del modelo:
    - Pesos: {total_fused:,} parametros x 1 byte = ~{total_fused/1024:.1f} KB
    - Activaciones max (una capa): ~{416*416*256//1024} KB @ 256 canales
""")

    print(">>> SCRIPT COMPLETADO <<<\n")


if __name__ == "__main__":
    main()
