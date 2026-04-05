#!/usr/bin/env python3
"""
numpy_ref.py — Referencia en NumPy puro para primitivas DPU INT8

Reimplementa cada operacion usando SOLO numpy y aritmetica de enteros.
Verifica contra el golden reference capturado de ONNX Runtime.

La clave: ningun float durante la inferencia.
Las escalas se precomputan una vez como (M0, n_shift) tal que:
    round(valor * scale_float)  ==  (valor * M0 + 2^(n-1)) >> n

Primitivas implementadas:
  layer_004  QuantizeLinear     float32 -> int8   (ARM, inevitable float)
  layer_005  QLinearConv        int8 x int8 -> int32 -> int8
  layer_006  QLinearLeakyRelu   int8 -> int8

Pipeline YOLOv4-416 INT8 (263 capas):
  ARM:  capas 003-004  Transpose + QuantizeLinear
  FPGA: capas 005-262  258 ops INT8 (6 primitivas)
  ARM:  post           DequantizeLinear x3 + YOLO decode

Primitivas FPGA:
  QLinearConv (110)  QLinearLeakyRelu (107)  QLinearAdd (23)
  QLinearConcat (10)  MaxPool (3)  Resize (2)

Uso:
  python numpy_ref.py
"""

import os
import re
import math
import numpy as np

GOLDEN_DIR = r"C:\project\vitis-ai\workspace\results\golden"

# =============================================================================
# LECTURA DE FICHEROS GOLDEN
# =============================================================================

def read_tensor(path):
    """
    Lee cualquier fichero *_activation.txt, weights.txt o bias.txt
    y devuelve un ndarray con el dtype y shape correctos.

    El fichero tiene cabecera con shape y dtype, luego '---', luego valores.
    """
    with open(path, encoding='utf-8') as f:
        content = f.read()

    header, _, data = content.partition('---\n')

    shape, dtype_str = None, 'float32'
    for line in header.splitlines():
        if line.startswith('shape:'):
            shape = list(map(int, re.findall(r'-?\d+', line.split(':', 1)[1])))
        elif line.startswith('dtype:'):
            dtype_str = line.split(':', 1)[1].strip()

    return np.array(data.split(), dtype=np.dtype(dtype_str)).reshape(shape)


def parse_params(params_path):
    """
    Lee params.txt y devuelve un dict con todos los valores.

    Maneja dos formatos de linea:
      'x_scale       : 0.00392157'         -> {'x_scale': 0.00392157}
      'init[1] nombre : 0.00392157 ...'    -> {'init_1': 0.00392157}
      'strides       : [1, 1]'             -> {'strides': [1, 1]}
    """
    params = {}
    with open(params_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '===' in line or ':' not in line:
                continue

            # Formato init[N]: 'init[2] nombre : valor ...'
            m = re.match(r'init\[(\d+)\]\s+\S+\s*:\s*([-\d.]+)', line)
            if m:
                params[f'init_{m.group(1)}'] = float(m.group(2))
                continue

            # Formato normal: 'clave : valor'
            key, _, rest = line.partition(':')
            key = key.strip()
            val = rest.strip()

            if val.startswith('['):                          # lista: [1, 1]
                params[key] = list(map(int, re.findall(r'-?\d+', val)))
            else:
                try:
                    params[key] = float(val.split()[0])     # numero
                except ValueError:
                    params[key] = val                        # string

    return params


# =============================================================================
# HERRAMIENTAS DE ARITMETICA ENTERA
# =============================================================================

def compute_multiplier_shift(scale_float, bits=30):
    """
    Convierte un factor de escala flotante en (M0, n_shift) para que:
        round(x * scale_float)  ~=  (x * M0 + 2^(n-1)) >> n

    Se hace una sola vez al cargar el modelo (tiempo de compilacion).
    Durante la inferencia solo se usan enteros.

    bits: precision del multiplicador (30 -> M0 < 2^30, cabe en int32)

    Ejemplo con scale=0.004779:
      M0=2563834  n=29  -> error=0.3 ppm
    """
    if scale_float <= 0:
        raise ValueError(f"scale debe ser positivo: {scale_float}")

    # Elegir n para que M0 este cerca de 2^bits (maximo aprovechamiento)
    n = bits - int(math.floor(math.log2(scale_float))) - 1
    n = max(n, 0)
    M0 = round(scale_float * (2 ** n))

    error_ppm = abs(M0 / 2**n - scale_float) / scale_float * 1e6
    return int(M0), int(n), error_ppm


def multiply_shift(arr, M0, n):
    """
    Multiplica cada elemento por M0 y desplaza n bits a la derecha.
    Equivalente a round(arr * scale_float) pero en aritmetica entera.

    arr: ndarray int32
    M0:  entero (multiplicador precomputado)
    n:   bits de desplazamiento

    Usa int64 internamente para evitar overflow en la multiplicacion.
    round-half-up: suma 2^(n-1) antes del shift.
    """
    result = arr.astype(np.int64) * np.int64(M0)
    if n > 0:
        result += np.int64(1) << np.int64(n - 1)   # redondeo
        result >>= np.int64(n)
    return result.astype(np.int32)


# =============================================================================
# PRIMITIVA: QuantizeLinear
# =============================================================================

def quantize_linear(x_float, scale, zero_point):
    """
    Cuantiza un tensor float32 a int8.

    Formula: y = clamp( round(x / scale) + zero_point, -128, 127 )

    Nota: esta operacion ocurre en el ARM (preparacion de entrada).
    Usa float porque la entrada ES float (imagen preprocesada 0..1).
    """
    y = np.round(x_float / scale).astype(np.int32) + int(zero_point)
    return np.clip(y, -128, 127).astype(np.int8)


# =============================================================================
# PRIMITIVA: QLinearConv
# =============================================================================

def qlinear_conv(x, w, bias, x_zp, w_zp, y_zp, M0, n_shift,
                 strides, pads, dilations):
    """
    Convolucion INT8 completa. Todo en aritmetica entera.

    Pasos:
      1. Padding con x_zp (los bordes representan 'cero' en float)
      2. Restar zero_points: x_shifted = x - x_zp  (int32)
                             w_shifted = w - w_zp  (int32)
      3. Acumular: acc = conv(x_shifted, w_shifted) + bias   [int32]
      4. Requantizar: y = multiply_shift(acc, M0, n_shift) + y_zp
      5. Saturar a int8

    x:    [N, C_in, H_in, W_in]   int8
    w:    [C_out, C_in, KH, KW]   int8
    bias: [C_out]                  int32
    """
    N, C_in, H_in, W_in = x.shape
    C_out, _,  KH,  KW  = w.shape
    sh, sw                = strides[0], strides[1]
    pt, pl, pb, pr        = pads[0], pads[1], pads[2], pads[3]
    dh, dw                = dilations[0], dilations[1]

    H_out = (H_in + pt + pb - dh * (KH - 1) - 1) // sh + 1
    W_out = (W_in + pl + pr - dw * (KW - 1) - 1) // sw + 1

    # Padding: valor x_zp -> tras restar x_zp quedara 0 (correcto)
    x_pad = np.pad(x.astype(np.int32),
                   ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                   constant_values=int(x_zp))

    x_sh = x_pad - int(x_zp)                      # [N, C_in, H_pad, W_pad]
    w_sh = w.astype(np.int32) - int(w_zp)         # [C_out, C_in, KH, KW]

    acc = np.zeros((N, C_out, H_out, W_out), dtype=np.int32)

    # Bucle sobre posiciones del kernel (9 iteraciones para 3x3)
    # En cada iteracion se procesa TODA la imagen de golpe con einsum
    for kh in range(KH):
        for kw in range(KW):
            # Parche de entrada para este punto del kernel
            h0 = kh * dh
            w0 = kw * dw
            patch = x_sh[:, :,
                         h0 : h0 + H_out * sh : sh,
                         w0 : w0 + W_out * sw : sw]   # [N, C_in, H_out, W_out]

            wk = w_sh[:, :, kh, kw]                   # [C_out, C_in]

            # Suma sobre canales de entrada: acc[n,oc,h,w] += sum_c patch*wk
            acc += np.einsum('nchw,oc->nohw', patch, wk)

    # Bias int32
    acc += bias[np.newaxis, :, np.newaxis, np.newaxis]

    # Requantizar y saturar
    y = multiply_shift(acc, M0, n_shift) + int(y_zp)
    return np.clip(y, -128, 127).astype(np.int8)


# =============================================================================
# PRIMITIVA: QLinearLeakyRelu
# =============================================================================

def qlinear_leaky_relu(x, x_zp, y_zp, M0_pos, n_pos, M0_neg, n_neg):
    """
    LeakyReLU en dominio INT8. Todo en aritmetica entera.

    x >= x_zp  (float >= 0):  y = multiply_shift(x - x_zp, M0_pos, n_pos) + y_zp
    x <  x_zp  (float <  0):  y = multiply_shift(x - x_zp, M0_neg, n_neg) + y_zp

    Los multiplicadores precomputan los factores de escala:
      M0_pos / 2^n_pos  ~=  x_scale / y_scale
      M0_neg / 2^n_neg  ~=  alpha * x_scale / y_scale

    La condicion se evalua directamente sobre los enteros (sin dequantizar).
    """
    x32      = x.astype(np.int32)
    x_shifted = x32 - int(x_zp)    # valor centrado en cero

    y_pos = multiply_shift(x_shifted, M0_pos, n_pos) + int(y_zp)
    y_neg = multiply_shift(x_shifted, M0_neg, n_neg) + int(y_zp)

    y = np.where(x32 >= int(x_zp), y_pos, y_neg)
    return np.clip(y, -128, 127).astype(np.int8)


# =============================================================================
# PRIMITIVA: QLinearAdd
# =============================================================================

def qlinear_add(a, b, a_scale, a_zp, b_scale, b_zp, y_scale, y_zp):
    """
    Suma de dos tensores INT8. Todo en aritmetica entera.

    Cada tensor tiene su propia escala. Hay que re-escalar ambos
    a la escala de salida antes de sumar.

    Clave: multiplicar cada input por su M0, sumar en int64
    (sin redondear todavia), y hacer UN solo shift al final.
    Si hicieramos dos multiply_shift separados, cada uno
    redondearia por su cuenta y perderiamos +-1.

    Pasos:
      1. Calcular M0_a y M0_b con el MISMO n (shift comun)
         M0_a / 2^n  ~=  a_scale / y_scale
         M0_b / 2^n  ~=  b_scale / y_scale
      2. Multiplicar en int64 (sin shift, toda la precision):
         temp_a = (A - a_zp) * M0_a
         temp_b = (B - b_zp) * M0_b
      3. Sumar en int64 (sin redondear):
         combined = temp_a + temp_b
      4. UN solo redondeo:
         y = (combined + 2^(n-1)) >> n  + y_zp
      5. Saturar a int8

    a, b:  [N, C, H, W]  int8  (misma forma)
    """
    ratio_a = a_scale / y_scale
    ratio_b = b_scale / y_scale

    # Elegir n comun: el MENOR de ambos.
    # Con n=min, ambos M0 quedan <= 2^30 (cabe en int32).
    # Con n=max, el M0 mayor se infla y puede superar int32 (bug en capas 107, 142).
    # Con n=min, el M0 menor pierde 1-2 bits de precision pero el resultado
    # sigue siendo exacto contra golden (verificado en 23/23 capas, 0 errores).
    _, n_a, _ = compute_multiplier_shift(ratio_a)
    _, n_b, _ = compute_multiplier_shift(ratio_b)
    n = min(n_a, n_b)

    # Recalcular ambos M0 con el mismo n
    M0_a = round(ratio_a * (2 ** n))
    M0_b = round(ratio_b * (2 ** n))

    # Multiplicar en int64 (SIN shift, conservamos toda la precision)
    a64 = (a.astype(np.int64) - np.int64(a_zp)) * np.int64(M0_a)
    b64 = (b.astype(np.int64) - np.int64(b_zp)) * np.int64(M0_b)

    # Sumar en int64 (todavia no hemos redondeado nada)
    combined = a64 + b64

    # UN solo redondeo al final
    if n > 0:
        combined += np.int64(1) << np.int64(n - 1)
        combined >>= np.int64(n)

    y = combined.astype(np.int32) + int(y_zp)
    return np.clip(y, -128, 127).astype(np.int8)


# =============================================================================
# PRIMITIVA: QLinearConcat
# =============================================================================

def qlinear_concat(a, b, a_scale, a_zp, b_scale, b_zp, y_scale, y_zp):
    """
    Concatenar dos tensores INT8 por canales. Todo en aritmetica entera.

    Re-escala cada tensor a la escala de salida usando multiply_shift,
    y luego los concatena por el eje de canales.

    Aqui no hace falta el truco del "un solo shift" porque A y B
    no se suman entre si — cada uno se requantiza por separado
    y luego se pegan. No hay acumulacion de errores de redondeo.

    Pasos:
      1. Re-escalar A: a' = multiply_shift(A - a_zp, M0_a, n_a) + y_zp
      2. Re-escalar B: b' = multiply_shift(B - b_zp, M0_b, n_b) + y_zp
      3. Concatenar: y = [a', b'] por el eje de canales (eje 1)
      4. Saturar a int8

    a:  [N, C_a, H, W]  int8
    b:  [N, C_b, H, W]  int8
    salida: [N, C_a+C_b, H, W]  int8
    """
    ratio_a = a_scale / y_scale
    ratio_b = b_scale / y_scale

    M0_a, n_a, _ = compute_multiplier_shift(ratio_a)
    M0_b, n_b, _ = compute_multiplier_shift(ratio_b)

    a_out = multiply_shift(a.astype(np.int32) - int(a_zp), M0_a, n_a) + int(y_zp)
    b_out = multiply_shift(b.astype(np.int32) - int(b_zp), M0_b, n_b) + int(y_zp)

    a_out = np.clip(a_out, -128, 127).astype(np.int8)
    b_out = np.clip(b_out, -128, 127).astype(np.int8)

    return np.concatenate([a_out, b_out], axis=1)


# =============================================================================
# PRIMITIVA: MaxPool
# =============================================================================

def maxpool(x, kernel_shape, strides, pads):
    """
    MaxPool: maximo en una ventana. NO hay requantizacion.

    Operacion simple: para cada posicion, encuentra el valor maximo
    en la ventana de kernel_shape. Como el maximo de int8 sigue siendo int8
    con la misma escala, no hay que hacer nada con los zero points.

    x:  [N, C, H, W]  int8
    kernel_shape: [KH, KW]  (5, 9, o 13 en este modelo)
    strides: [sH, sW]  (siempre [1,1] en este modelo)
    pads: [top, left, bottom, right]
    """
    N, C, H, W = x.shape
    KH, KW = kernel_shape[0], kernel_shape[1]
    sh, sw = strides[0], strides[1]
    pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]

    # Padding con -128 (el minimo de int8, asi nunca gana como maximo)
    x_pad = np.pad(x.astype(np.int32),
                   ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                   constant_values=-128)

    H_out = (H + pt + pb - KH) // sh + 1
    W_out = (W + pl + pr - KW) // sw + 1

    y = np.full((N, C, H_out, W_out), -128, dtype=np.int32)

    # Para cada posicion del kernel, actualizar el maximo
    for kh in range(KH):
        for kw in range(KW):
            patch = x_pad[:, :,
                          kh : kh + H_out * sh : sh,
                          kw : kw + W_out * sw : sw]
            y = np.maximum(y, patch)

    return y.astype(np.int8)


# =============================================================================
# PRIMITIVA: Resize (nearest neighbor 2x)
# =============================================================================

def resize_nearest(x):
    """
    Resize 2x con nearest neighbor. NO hay calculo.

    Cada pixel se duplica en un bloque de 2×2:
      pixel(h, w) se copia a:
        (2h,   2w)   (2h,   2w+1)
        (2h+1, 2w)   (2h+1, 2w+1)

    x:  [N, C, H, W]  int8
    salida: [N, C, 2H, 2W]  int8
    """
    # np.repeat duplica cada elemento a lo largo de un eje
    y = np.repeat(x, 2, axis=2)   # duplicar filas:  H -> 2H
    y = np.repeat(y, 2, axis=3)   # duplicar columnas: W -> 2W
    return y


# =============================================================================
# MODELO DE MEMORIA — bus de 32 bits, 4 int8 por word
# =============================================================================
#
# Especificacion minima del bus DPU <-> RAM:
#
#   word de 32 bits:  [31:24]=byte3  [23:16]=byte2  [15:8]=byte1  [7:0]=byte0
#   layout en RAM:    NCHW plano, C-order (mismo que numpy por defecto)
#   alineacion:       los tensores empiezan en dir. multiplo de 4
#
# Esta es la interfaz que el RTL en SystemVerilog debe implementar.
# Aqui simulamos esa misma memoria para que Python y SV sean identicos.

def tensor_to_words(tensor_int8):
    """
    Empaqueta un tensor int8 en palabras de 32 bits (4 bytes por word).

    El tensor se aplana en orden NCHW (C-order) y se agrupa de 4 en 4.
    Si el numero de elementos no es multiplo de 4, se rellena con ceros.

    Devuelve array uint32.

    Ejemplo con 8 bytes [-10, -25, 3, 7, 127, -128, 0, 1]:
      word[0] = 0xF6_E7_03_07  ← bytes en orden little-endian dentro del word
      word[1] = 0x7F_80_00_01
    """
    flat = tensor_int8.flatten().view(np.uint8)          # mismo bits, sin signo
    pad  = (-len(flat)) % 4                              # bytes de relleno
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    words = flat.reshape(-1, 4)                          # grupos de 4 bytes
    # empaquetar: byte0 en bits [7:0], byte3 en bits [31:24]
    result = (words[:, 0].astype(np.uint32)
            | words[:, 1].astype(np.uint32) << 8
            | words[:, 2].astype(np.uint32) << 16
            | words[:, 3].astype(np.uint32) << 24)
    return result


def words_to_tensor(words_uint32, shape, dtype=np.int8):
    """
    Recupera un tensor desde palabras de 32 bits.
    Operacion inversa de tensor_to_words. Soporta int8 e int32.
    """
    # n_bytes = numero de elementos × bytes por elemento
    n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    # desempaquetar los 4 bytes de cada word (little-endian)
    b0 = (words_uint32         & 0xFF).astype(np.uint8)
    b1 = (words_uint32 >>  8   & 0xFF).astype(np.uint8)
    b2 = (words_uint32 >> 16   & 0xFF).astype(np.uint8)
    b3 = (words_uint32 >> 24   & 0xFF).astype(np.uint8)
    flat = np.stack([b0, b1, b2, b3], axis=1).flatten()[:n_bytes]
    return flat.view(dtype).reshape(shape)


def check_memory_roundtrip(tensor, name):
    """
    Verifica que empaquetar y desempaquetar devuelve exactamente el tensor original.
    """
    words     = tensor_to_words(tensor)
    recovered = words_to_tensor(words, tensor.shape, tensor.dtype)
    ok = np.array_equal(tensor, recovered)
    status = 'PASS' if ok else 'FAIL'
    n_words = len(words)
    print(f"  [{status}] memoria {name}  "
          f"{tensor.nbytes} bytes -> {n_words} words de 32b "
          f"({n_words*4 - tensor.nbytes} bytes padding)")


# =============================================================================
# DATOS QUE NECESITA CADA OPERACION
# =============================================================================
#
# Cada capa necesita datos de entrada (activaciones) y produce datos de salida.
# Algunas capas (Conv) tambien necesitan pesos y bias.
# Todos estos datos estan en DDR, que es la RAM compartida entre ARM y FPGA.
#
# La pregunta clave es: que datos hay que tener listos para cada capa?
#
# ---- QLinearConv (110 capas, la operacion pesada) ----
#
#   Necesita:
#     - activacion de entrada  [1, C_in, H, W]        int8   (de la capa anterior)
#     - pesos del filtro       [C_out, C_in, KH, KW]  int8   (fijos, del modelo)
#     - bias                   [C_out]                 int32  (fijos, del modelo)
#     - 7 numeros de configuracion:
#         x_zp, w_zp, y_zp     (zero points, enteros)
#         M0, n_shift           (requantizacion, enteros)
#         stride, pad           (geometria)
#
#   Produce:
#     - activacion de salida   [1, C_out, H_out, W_out]  int8
#
#   Variantes en este modelo:
#     1x1 stride 1:  66 capas, pad=[0,0,0,0]       — pointwise, sin padding
#     3x3 stride 1:  37 capas, pad=[1,1,1,1]       — padding simetrico
#     3x3 stride 2:   7 capas, pad=[1,1,0,0]       — padding asimetrico (downsample)
#
# ---- QLinearLeakyRelu (107 capas) ----
#
#   Necesita:
#     - activacion de entrada  [1, C, H, W]  int8   (de la capa anterior)
#     - 6 numeros de configuracion:
#         x_zp, y_zp           (zero points)
#         M0_pos, n_pos        (rama positiva: x >= x_zp)
#         M0_neg, n_neg        (rama negativa: x < x_zp)
#
#   Produce:
#     - activacion de salida   [1, C, H, W]  int8   (misma forma)
#
#   NO necesita pesos ni bias. Solo lee y escribe activaciones.
#
# ---- QLinearAdd (23 capas) ----
#
#   Necesita:
#     - activacion A  [1, C, H, W]  int8   (de una capa anterior)
#     - activacion B  [1, C, H, W]  int8   (de OTRA capa anterior, skip connection)
#     - 6 numeros: scale_a/zp_a, scale_b/zp_b, scale_y/zp_y
#
#   Produce:
#     - activacion de salida  [1, C, H, W]  int8
#
#   Importante: tiene DOS entradas de activacion (A + B).
#   La entrada B viene de una capa anterior guardada (residual/skip).
#
# ---- QLinearConcat (10 capas) ----
#
#   Necesita:
#     - activacion A  [1, C_a, H, W]  int8
#     - activacion B  [1, C_b, H, W]  int8   (puede tener distinto C)
#     - 6 numeros: scale_a/zp_a, scale_b/zp_b, scale_y/zp_y
#
#   Produce:
#     - activacion de salida  [1, C_a+C_b, H, W]  int8  (canales concatenados)
#
#   Tambien tiene DOS entradas. El output tiene mas canales (suma de ambos).
#
# ---- MaxPool (3 capas, SPP) ----
#
#   Necesita:
#     - activacion de entrada  [1, 512, 13, 13]  int8
#     - kernel_size (5, 9, o 13)
#
#   Produce:
#     - activacion de salida   [1, 512, 13, 13]  int8  (misma forma)
#
#   Operacion simple: maximo de una ventana. No hay pesos, no hay escalas,
#   no hay requantizacion. Solo comparar int8 y quedarse con el mayor.
#   stride=1 con padding, asi que la salida tiene el mismo tamano.
#
# ---- Resize (2 capas, neck) ----
#
#   Necesita:
#     - activacion de entrada  [1, C, H, W]  int8
#
#   Produce:
#     - activacion de salida   [1, C, 2H, 2W]  int8  (el doble de tamano)
#
#   Operacion trivial: nearest neighbor. Cada pixel se duplica 2x2.
#   No hay pesos, no hay escalas, no hay calculo. Solo copiar datos.


def calc_layer_data(op, in_shape, out_shape, w_shape=None):
    """
    Para una capa, calcula cuantos bytes ocupa cada dato.

    Devuelve dict con los bytes de cada pieza:
      act_in:    activacion de entrada (int8)
      act_in2:   segunda activacion (Add/Concat, int8)
      weights:   pesos (Conv, int8)
      bias:      bias (Conv, int32 = 4 bytes por canal)
      act_out:   activacion de salida (int8)
      total:     suma de todo
    """
    in_bytes = 1
    for s in in_shape:
        in_bytes *= s

    out_bytes = 1
    for s in out_shape:
        out_bytes *= s

    w_bytes = 0
    if w_shape:
        w_bytes = 1
        for s in w_shape:
            w_bytes *= s

    bias_bytes = out_shape[1] * 4 if w_shape else 0

    # Add y Concat necesitan una segunda activacion de entrada
    act2_bytes = in_bytes if op in ('QLinearAdd', 'QLinearConcat') else 0

    return {
        'act_in':  in_bytes,
        'act_in2': act2_bytes,
        'weights': w_bytes,
        'bias':    bias_bytes,
        'act_out': out_bytes,
        'total':   in_bytes + act2_bytes + w_bytes + bias_bytes + out_bytes,
    }


def print_layer_data(idx, op, in_shape, out_shape, w_shape=None,
                     kernel=None, stride=1, pad=0):
    """
    Muestra que datos necesita una capa y cuanto ocupan.
    """
    d = calc_layer_data(op, in_shape, out_shape, w_shape)

    print(f"  [{idx:03d}] {op}")
    print(f"    LEER  activacion  {str(in_shape):25s}  {d['act_in']:>10,} bytes")
    if d['act_in2']:
        print(f"    LEER  activacion2 {str(in_shape):25s}  {d['act_in2']:>10,} bytes")
    if d['weights']:
        print(f"    LEER  pesos       {str(w_shape):25s}  {d['weights']:>10,} bytes")
        print(f"    LEER  bias        [{out_shape[1]}] int32"
              f"{'':17s}  {d['bias']:>10,} bytes")
    print(f"    ESCR  activacion  {str(out_shape):25s}  {d['act_out']:>10,} bytes")
    if kernel:
        print(f"    config: kernel={kernel}  stride={stride}  pad={pad}")
    print(f"    TOTAL datos: {d['total']:,} bytes")


# =============================================================================
# CHECK: comparacion contra golden
# =============================================================================

def check(computed, golden, name):
    """
    Compara elemento a elemento. Para aritmetica entera la tolerancia es 0.
    Muestra los primeros valores erroneos si falla.
    """
    diff    = np.abs(computed.astype(np.int32) - golden.astype(np.int32))
    n_err   = int(np.sum(diff > 0))
    n_total = computed.size

    if n_err == 0:
        print(f"  [PASS] {name}  ({n_total} valores)")
    else:
        pct_ok = 100.0 * (n_total - n_err) / n_total
        print(f"  [FAIL] {name}  {n_err}/{n_total} errores  ({pct_ok:.2f}% OK)")
        flat_c = computed.flatten()
        flat_g = golden.flatten()
        flat_d = diff.flatten()
        indices = np.where(flat_d > 0)[0][:8]
        for i in indices:
            print(f"    [{i:7d}]  calculado={flat_c[i]:5}  golden={flat_g[i]:5}"
                  f"  diff={flat_d[i]}")

    return n_err == 0


# =============================================================================
# VERIFICACION CAPA A CAPA
# =============================================================================

def verify_layer_004():
    d = os.path.join(GOLDEN_DIR, 'layer_004_QuantizeLinear')
    p = parse_params(os.path.join(d, 'params.txt'))

    scale = p['init_1']
    zp    = int(p['init_2'])

    print(f"\n[004] QuantizeLinear")
    print(f"      scale={scale:.8f}  zp={zp}")

    x      = read_tensor(os.path.join(d, 'input_activation.txt'))   # float32
    golden = read_tensor(os.path.join(d, 'output_activation.txt'))  # int8

    result = quantize_linear(x, scale, zp)
    check(result, golden, 'QuantizeLinear')
    return result


def verify_layer_005():
    d = os.path.join(GOLDEN_DIR, 'layer_005_QLinearConv')
    p = parse_params(os.path.join(d, 'params.txt'))

    x_scale = p['x_scale'];  x_zp = int(p['x_zero_point'])
    w_scale = p['w_scale'];  w_zp = int(p['w_zero_point'])
    y_scale = p['y_scale'];  y_zp = int(p['y_zero_point'])

    M_float          = x_scale * w_scale / y_scale
    M0, n_shift, err = compute_multiplier_shift(M_float)

    print(f"\n[005] QLinearConv  [1,3,416,416] -> [1,32,416,416]")
    print(f"      kernel={p['kernel_shape']}  strides={p['strides']}"
          f"  pads={p['pads']}  dilations={p['dilations']}")
    print(f"      x_scale={x_scale:.8f}  x_zp={x_zp}")
    print(f"      w_scale={w_scale:.8f}  w_zp={w_zp}")
    print(f"      y_scale={y_scale:.8f}  y_zp={y_zp}")
    print(f"      M={M_float:.8f}  ->  M0={M0}  n={n_shift}  error={err:.1f}ppm")

    x      = read_tensor(os.path.join(d, 'input_activation.txt'))
    w      = read_tensor(os.path.join(d, 'weights.txt'))
    bias   = read_tensor(os.path.join(d, 'bias.txt'))
    golden = read_tensor(os.path.join(d, 'output_activation.txt'))

    result = qlinear_conv(x, w, bias, x_zp, w_zp, y_zp, M0, n_shift,
                          strides=p['strides'], pads=p['pads'],
                          dilations=p['dilations'])
    check(result, golden, 'QLinearConv')
    return result


def verify_layer_006():
    d = os.path.join(GOLDEN_DIR, 'layer_006_QLinearLeakyRelu')
    p = parse_params(os.path.join(d, 'params.txt'))

    x_scale = p['x_scale'];  x_zp = int(p['x_zero_point'])
    y_scale = p['y_scale'];  y_zp = int(p['y_zero_point'])
    alpha   = p['alpha']

    M_pos            = x_scale / y_scale
    M_neg            = alpha * x_scale / y_scale
    M0_pos, n_pos, _ = compute_multiplier_shift(M_pos)
    M0_neg, n_neg, _ = compute_multiplier_shift(M_neg)

    print(f"\n[006] QLinearLeakyRelu  [1,32,416,416] -> [1,32,416,416]")
    print(f"      x_scale={x_scale:.8f}  x_zp={x_zp}")
    print(f"      y_scale={y_scale:.8f}  y_zp={y_zp}  alpha={alpha:.4f}")
    print(f"      M_pos={M_pos:.6f}  ->  M0={M0_pos}  n={n_pos}")
    print(f"      M_neg={M_neg:.6f}  ->  M0={M0_neg}  n={n_neg}")

    x      = read_tensor(os.path.join(d, 'input_activation.txt'))
    golden = read_tensor(os.path.join(d, 'output_activation.txt'))

    result = qlinear_leaky_relu(x, x_zp, y_zp, M0_pos, n_pos, M0_neg, n_neg)
    check(result, golden, 'QLinearLeakyRelu')
    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  numpy_ref.py — Primitivas DPU en aritmetica entera")
    print("=" * 60)

    # ── 1. Verificacion de primitivas contra golden ──────────────────────────
    verify_layer_004()
    result_005 = verify_layer_005()
    verify_layer_006()

    # ── 2. Modelo de memoria: packing 32 bits ───────────────────────────────
    print()
    print("--- memoria: packing 4xint8 por word de 32 bits ---")

    d      = os.path.join(GOLDEN_DIR, 'layer_005_QLinearConv')
    x      = read_tensor(os.path.join(d, 'input_activation.txt'))   # [1,3,416,416]
    w      = read_tensor(os.path.join(d, 'weights.txt'))             # [32,3,3,3]
    bias   = read_tensor(os.path.join(d, 'bias.txt'))                # [32] int32
    out    = read_tensor(os.path.join(d, 'output_activation.txt'))   # [1,32,416,416]

    check_memory_roundtrip(x,    'activacion entrada [1,3,416,416]')
    check_memory_roundtrip(w,    'pesos              [32,3,3,3]   ')
    check_memory_roundtrip(bias, 'bias               [32] int32  ')
    check_memory_roundtrip(out,  'activacion salida  [1,32,416,416]')

    # ── 3. Que datos necesita cada tipo de operacion ───────────────────────
    print()
    print("--- datos por tipo de operacion (un ejemplo de cada) ---")
    print()

    # Conv 3x3 stride 1 (la mas comun: 37 capas)
    print_layer_data(5, 'QLinearConv',
                     (1,3,416,416), (1,32,416,416), (32,3,3,3),
                     kernel=(3,3), stride=1, pad=1)
    print()

    # Conv 1x1 (pointwise, 66 capas)
    print_layer_data(9, 'QLinearConv',
                     (1,64,208,208), (1,64,208,208), (64,64,1,1),
                     kernel=(1,1), stride=1, pad=0)
    print()

    # Conv 3x3 stride 2 (downsample, 7 capas)
    print_layer_data(7, 'QLinearConv',
                     (1,32,416,416), (1,64,208,208), (64,32,3,3),
                     kernel=(3,3), stride=2, pad='[1,1,0,0]')
    print()

    # LeakyRelu (107 capas) — solo lee y escribe activaciones
    print_layer_data(6, 'QLinearLeakyRelu',
                     (1,32,416,416), (1,32,416,416))
    print()

    # Add (23 capas) — dos entradas, skip connection
    print_layer_data(17, 'QLinearAdd',
                     (1,64,208,208), (1,64,208,208))
    print()

    # Concat (10 capas) — dos entradas, concatena canales
    print_layer_data(20, 'QLinearConcat',
                     (1,64,208,208), (1,128,208,208))
    print()

    # MaxPool (3 capas, SPP) — solo maximo, sin pesos ni escalas
    print_layer_data(187, 'MaxPool',
                     (1,512,13,13), (1,512,13,13),
                     kernel=(5,5), stride=1, pad=2)
    print()

    # Resize (2 capas) — duplicar pixeles, sin calculo
    print_layer_data(199, 'Resize',
                     (1,256,13,13), (1,256,26,26))
    print()

    # La capa mas pesada de todo el modelo
    print_layer_data(148, 'QLinearConv',
                     (1,512,26,26), (1,1024,13,13), (1024,512,3,3),
                     kernel=(3,3), stride=2, pad='[1,1,0,0]')

    # ── 4. Secuencia completa: que pasa paso a paso ─────────────────────────
    print()
    print("--- secuencia completa de operaciones ---")
    print()
    print("  PASO 1: ARM prepara la imagen")
    print("    - Cargar JPEG, resize a 416x416")
    print("    - Normalizar pixeles a [0.0, 1.0] float32")
    print("    - Transpose NHWC -> NCHW: [1,3,416,416] float32")
    print("    - QuantizeLinear: round(pixel/0.003921) + (-128)")
    print("      resultado: [1,3,416,416] int8 = 519,168 bytes")
    print()
    print("  PASO 2: ARM escribe la imagen int8 en DDR")
    print("    - Empaquetar 4 int8 por word de 32 bits")
    print("    - 519,168 bytes = 129,792 words")
    print("    - El FPGA leera estos datos cuando los necesite")
    print()
    print("  PASO 3: ARM carga pesos de la capa 005 en DDR")
    print("    - pesos [32,3,3,3] int8 = 864 bytes = 216 words")
    print("    - bias  [32] int32      = 128 bytes =  32 words")
    print("    - Estos son datos FIJOS del modelo, no cambian entre imagenes")
    print()
    print("  PASO 4: ARM dice al FPGA 'ejecuta capa 005'")
    print("    - Le pasa: donde esta el input, donde estan los pesos,")
    print("      donde dejar el output, dimensiones, zero points, M0, n_shift")
    print("    - Son ~20 numeros de 32 bits (configuracion)")
    print()
    print("  PASO 5: FPGA ejecuta la capa")
    print("    - Lee los 519,168 bytes de activacion de DDR")
    print("    - Lee los 864 bytes de pesos de DDR")
    print("    - Lee los 128 bytes de bias de DDR")
    print("    - Calcula la convolucion INT8")
    print("    - Escribe 5,537,792 bytes de salida en DDR")
    print()
    print("  PASO 6: repetir pasos 3-5 para las 258 capas")
    print("    - Cada capa lee su input (salida de la capa anterior)")
    print("    - Las capas Conv necesitan pesos nuevos cada vez")
    print("    - Las capas LeakyRelu/Add/MaxPool/Resize NO necesitan pesos")
    print()
    print("  PASO 7: ARM recoge los 3 resultados finales de DDR")
    print("    - head 52x52: [1,255,52,52] int8 = 689,520 bytes")
    print("    - head 26x26: [1,255,26,26] int8 = 172,380 bytes")
    print("    - head 13x13: [1,255,13,13] int8 =  43,095 bytes")
    print()
    print("  PASO 8: ARM post-procesa")
    print("    - DequantizeLinear: (int8 - zp) * scale -> float32")
    print("    - YOLO decode: sigmoid, anchors, NMS")
    print("    - Resultado: bounding boxes")
    print()
    print("  RESUMEN DE DATOS:")
    print("    Pesos totales (110 capas Conv): 61.3 MB")
    print("    Activacion mas grande:           5.3 MB (32ch x 416x416)")
    print("    Datos totales movidos/frame:     333 MB")
    print("    3 salidas de deteccion:          0.9 MB")
    print()
    print("=" * 60)


if __name__ == '__main__':
    main()
