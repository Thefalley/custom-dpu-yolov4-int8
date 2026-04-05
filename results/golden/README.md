# Golden Reference — YOLOv4 INT8 QLinearConv

Referencia golden para verificacion de implementacion hardware (DPU).
Cada carpeta contiene los tensores de entrada y salida exactos de una capa,
capturados durante una inferencia real con ONNX Runtime sobre la imagen
`cache_autobus.jpg` (416x416, letterbox, float32/255).

---

## 1. Estructura de directorios

```
golden/
├── README.md
├── layer_000_GraphOutput/      <- salida final del decoder (float32)
├── layer_001_GraphOutput/
├── layer_002_GraphOutput/
├── layer_003_Transpose/
├── layer_004_QuantizeLinear/   <- entrada cuantizada a INT8
├── layer_005_QLinearConv/      <- primera convolucion INT8
│   ├── input_activation.txt
│   ├── weights.txt
│   ├── bias.txt
│   ├── output_activation.txt
│   └── params.txt
├── layer_006_QLinearLeakyRelu/
│   ├── input_activation.txt
│   ├── output_activation.txt
│   └── params.txt
...
└── layer_262_Transpose/
```

Capas 000-002: salidas finales del decoder (float32, post-DequantizeLinear)
Capas 003-262: pipeline INT8 completa (desde preproceso hasta ultima conv)

---

## 2. Formato de cada fichero de texto

### Cabecera (8 lineas fijas antes de `---`)

```
=== INPUT ACTIVATION — layer 005 QLinearConv ===   <- tipo y numero de capa
shape: [1, 3, 416, 416]                            <- dimensiones [N, C, H, W]
dtype: int8                                        <- tipo de dato
numel: 519168                                      <- total de valores = N*C*H*W
min:   -127.000000                                 <- minimo del tensor
max:   127.000000                                  <- maximo del tensor
mean:  14.022346                                   <- media (float32)
std:   56.523117                                   <- desviacion estandar
---                                                <- separador: datos a partir de aqui
```

### Cuerpo de datos

Valores separados por espacios, partidos en lineas de ~100 caracteres.
No hay otro delimitador. La secuencia es lineal, en orden **row-major (C-order)**,
es decir, el ultimo indice varia mas rapido (W varia mas rapido que H, H mas que C...).

```
0 0 0 0 -127 45 32 ...
-25 -128 3 17 ...
```

Para int8/int32: enteros decimales con signo.
Para float32:   6 decimales fijos (ej: `-7.943306`).

---

## 3. Layout de los tensores

### Activaciones: formato NCHW

ONNX usa NCHW (batch, canales, altura, anchura).
Siempre N=1 en este modelo (inferencia unitaria).

```
elemento [n, c, h, w]  ->  indice_flat = n*C*H*W + c*H*W + h*W + w
```

Ejemplo: tensor [1, 32, 416, 416]  (N=1, C=32, H=416, W=416)

```
pixel en canal c=3, fila h=10, columna w=20:
  indice = 0*32*416*416 + 3*416*416 + 10*416 + 20
         = 0 + 519168 + 4160 + 20
         = 523348
```

### Pesos QLinearConv: formato OIHW

```
peso [oc, ic, kh, kw]  ->  indice_flat = oc*IC*KH*KW + ic*KH*KW + kh*KW + kw
```

Ejemplo: weights [32, 3, 3, 3]  (OC=32, IC=3, KH=3, KW=3)

```
kernel del filtro oc=0, canal_entrada ic=1, posicion kh=2, kw=1:
  indice = 0*3*3*3 + 1*3*3 + 2*3 + 1
         = 0 + 9 + 6 + 1
         = 16
```

### Bias: formato [OC]

Array 1D de int32, un valor por canal de salida.
El valor ya incluye el ajuste de escala segun la convencion ONNX:

```
bias_float = bias_int32 * x_scale * w_scale
```

---

## 4. Cuantizacion INT8

### Dequantizacion (int8 → float)

```
float_val = (int8_val - zero_point) * scale
```

Los parametros `scale` y `zero_point` estan en `params.txt` de cada capa.

Ejemplo (layer_005):
```
x_scale      = 0.00392157    y_scale      = 0.25315899
x_zero_point = -128          y_zero_point = -17
```

```
float_entrada = (int8_entrada - (-128)) * 0.00392157
float_salida  = (int8_salida  - (-17))  * 0.25315899
```

### Rango representable

| dtype | zero_point | scale    | rango float aprox |
|-------|-----------|----------|-------------------|
| int8  | -128      | 0.003922 | [0.0, 1.0]        |
| int8  | 0         | 0.031250 | [-4.0, +3.97]     |
| int8  | -17       | 0.253159 | [-27.9, +36.0]    |

---

## 5. Operacion QLinearConv paso a paso

Esta es la operacion central que ejecuta el DPU. Todo en aritmetica entera.

### Inputs necesarios (de los ficheros golden)

```
input_activation.txt  -> x_q[N, IC, H_in, W_in]   int8
weights.txt           -> w_q[OC, IC, KH, KW]        int8
bias.txt              -> b_q[OC]                     int32
params.txt            -> x_scale, x_zp, w_scale, w_zp, y_scale, y_zp,
                         strides, pads, dilations, kernel_shape
```

### Algoritmo

```
for n in range(N):
  for oc in range(OC):
    for h_out in range(H_out):
      for w_out in range(W_out):

        # 1. Acumulacion INT32
        acc = 0  # int32
        for ic in range(IC):
          for kh in range(KH):
            for kw in range(KW):
              h_in = h_out * stride_h + kh * dilation_h - pad_top
              w_in = w_out * stride_w + kw * dilation_w - pad_left
              if 0 <= h_in < H_in and 0 <= w_in < W_in:
                x_val = int(x_q[n, ic, h_in, w_in]) - x_zp   # int16
                w_val = int(w_q[oc, ic, kh, kw])  - w_zp     # int16, w_zp=0
                acc  += x_val * w_val                          # int32

        # 2. Sumar bias (ya escalado por x_scale * w_scale en ONNX)
        acc += b_q[oc]  # int32

        # 3. Requantizacion: escalar acc al rango de salida
        #    M = x_scale * w_scale / y_scale  (implementar como multiply+shift)
        M = x_scale * w_scale / y_scale       # float, tipicamente < 1
        y_raw = round(acc * M) + y_zp         # int32

        # 4. Saturacion a int8
        y_q[n, oc, h_out, w_out] = clamp(y_raw, -128, 127)
```

### Requantizacion en hardware (multiply-shift)

M se descompone como:   M = M0 * 2^(-n)   con M0 in [0.5, 1.0)

```python
import math
n_shift = max(0, -int(math.floor(math.log2(M))))
M0_int  = round(M * 2**n_shift)          # entero de 32 bits
# En hardware: (acc * M0_int) >> n_shift  con rounding
```

---

## 6. Uso en SystemVerilog

### Tarea para leer un fichero de activacion

```systemverilog
// Lee un fichero golden (int8) en un array de memoria.
// Salta la cabecera (lineas hasta "---") y lee los valores decimales.
task automatic read_golden_int8(
    input  string        filename,
    output logic signed [7:0] mem[],
    output int           shape[4]   // [N, C, H, W]
);
    integer fd, ret, idx;
    string  line;
    integer val;

    fd = $fopen(filename, "r");
    if (fd == 0) begin
        $fatal(1, "Cannot open %s", filename);
    end

    // Leer cabecera hasta encontrar "---"
    while (!$feof(fd)) begin
        ret = $fgets(line, fd);
        if (line.substr(0, 4) == "shape") begin
            // Parsear "shape: [N, C, H, W]"
            ret = $sscanf(line, "shape: [%0d, %0d, %0d, %0d]",
                          shape[0], shape[1], shape[2], shape[3]);
        end
        if (line.substr(0, 3) == "---") break;
    end

    // Leer valores enteros hasta EOF
    idx = 0;
    while (!$feof(fd)) begin
        ret = $fscanf(fd, " %d", val);
        if (ret == 1) begin
            mem[idx] = signed'(val[7:0]);
            idx++;
        end
    end
    $fclose(fd);
endtask
```

### Indexar un pixel concreto (NCHW)

```systemverilog
// Acceder a pixel [n, c, h, w] de un tensor NCHW
function automatic int idx_nchw(
    input int n, c, h, w,
    input int N, C, H, W
);
    return n*C*H*W + c*H*W + h*W + w;
endfunction

// Ejemplo: canal 3, fila 10, columna 20 de tensor [1,32,416,416]
int pixel_idx = idx_nchw(0, 3, 10, 20, 1, 32, 416, 416);
// pixel_idx == 523348
logic signed [7:0] pixel_val = input_mem[pixel_idx];
```

### Indexar un peso (OIHW)

```systemverilog
function automatic int idx_oihw(
    input int oc, ic, kh, kw,
    input int OC, IC, KH, KW
);
    return oc*IC*KH*KW + ic*KH*KW + kh*KW + kw;
endfunction
```

### Verificacion de salida (comparar DPU vs golden)

```systemverilog
task automatic verify_output(
    input logic signed [7:0] dpu_out[],
    input logic signed [7:0] golden[],
    input int                numel,
    input string             layer_name
);
    int errors = 0;
    for (int i = 0; i < numel; i++) begin
        if (dpu_out[i] !== golden[i]) begin
            $display("[FAIL] %s [%0d]: got %0d, expected %0d",
                     layer_name, i, dpu_out[i], golden[i]);
            errors++;
            if (errors >= 10) begin
                $display("... (mas errores omitidos)");
                break;
            end
        end
    end
    if (errors == 0)
        $display("[PASS] %s — %0d valores correctos", layer_name, numel);
    else
        $display("[FAIL] %s — %0d errores sobre %0d", layer_name, errors, numel);
endtask
```

### Ejemplo de testbench completo (layer_005 QLinearConv)

```systemverilog
module tb_qlinearconv_005;

    // Parametros de la capa (de params.txt)
    localparam int IC = 3, OC = 32, KH = 3, KW = 3;
    localparam int H_IN = 416, W_IN = 416;
    localparam int H_OUT = 416, W_OUT = 416;
    localparam int PAD = 1, STRIDE = 1;

    // Cuantizacion (de params.txt)
    localparam shortint X_ZP  = -128;
    localparam shortint W_ZP  = 0;
    localparam shortint Y_ZP  = -17;
    // M = x_scale * w_scale / y_scale = 0.00392157 * 0.30857342 / 0.25315899
    // M = 0.004779...  -> M0=0.611, n=7  -> M0_int=78, shift=7
    localparam int M0_INT  = 78;
    localparam int N_SHIFT = 7;

    // Memorias
    logic signed [7:0] input_mem  [IC*H_IN*W_IN];
    logic signed [7:0] weight_mem [OC*IC*KH*KW];
    logic signed [31:0] bias_mem  [OC];
    logic signed [7:0] golden_mem [OC*H_OUT*W_OUT];
    logic signed [7:0] dpu_out    [OC*H_OUT*W_OUT];

    int shape[4];

    initial begin
        // Cargar ficheros golden
        read_golden_int8("layer_005_QLinearConv/input_activation.txt",
                         input_mem, shape);
        read_golden_int8("layer_005_QLinearConv/weights.txt",
                         weight_mem, shape);
        // bias: int32, leer con fscanf adaptado
        read_golden_int8("layer_005_QLinearConv/output_activation.txt",
                         golden_mem, shape);

        // Aqui conectar DUT (tu implementacion de QLinearConv)
        // dut.run(input_mem, weight_mem, bias_mem, dpu_out);

        // Verificar
        verify_output(dpu_out, golden_mem, OC*H_OUT*W_OUT, "layer_005_QLinearConv");
        $finish;
    end

endmodule
```

---

## 7. Tabla resumen de capas clave

| # | Op | Shape entrada | Shape salida | HW objetivo |
|---|----|----|----|----|
| 004 | QuantizeLinear | [1,3,416,416] float | [1,3,416,416] int8 | ARM PS |
| 005 | QLinearConv | [1,3,416,416] | [1,32,416,416] | FPGA PL |
| 007 | QLinearConv | [1,32,416,416] | [1,64,208,208] stride=2 | FPGA PL |
| 017 | QLinearAdd | [1,64,208,208] | [1,64,208,208] | FPGA PL |
| 020 | QLinearConcat | [1,64,208,208] x2 | [1,128,208,208] | FPGA PL |
| 248 | Transpose | [1,255,26,26] | [1,26,26,255] | ARM PS |
| 000-002 | GraphOutput | decode | [1,N,N,255] float | ARM PS |

Capas 005-246 son candidatas a ejecucion en DPU (FPGA PL).
Capas 003-004 y 247-262 son pre/postproceso en ARM PS.

---

## 8. Notas de precision

- Los tensores son **exactos** (capturados directamente de ONNX Runtime).
- La aritmetica INT8 es determinista: la comparacion DPU vs golden debe dar
  diferencia cero si la implementacion es correcta.
- Tolerancia aceptable: **0 errores** para capas INT8.
  Para GraphOutput (float32 post-decode): tolerancia +/- 1 ULP.
- Si hay diferencias sistematicas en muchos canales, verificar:
  1. El calculo de M y el redondeo del multiply-shift
  2. El manejo de padding (valores de relleno = x_zero_point, NO 0)
  3. El orden de los datos (NCHW vs NHWC)

---

---

## 9. Visualizacion de activaciones — vis_activation.py

Script: `workspace/scripts/vis_activation.py`

Lee cualquier fichero `.txt` del golden, extrae el tensor completo usando
los metadatos de la cabecera, y genera un PNG con todos los canales como
mapas de calor.

### Como funciona el parseo (datos vienen 100% del fichero)

El script lee la cabecera del fichero y extrae:

| Campo cabecera | Uso en el script                                    |
|----------------|-----------------------------------------------------|
| `shape:`       | `np.array(tokens).reshape(shape)` — reorganiza el flat array en el tensor correcto |
| `dtype:`       | `np.dtype(dtype)` — convierte tokens al tipo exacto (int8, float32, int32...) |
| `numel:`       | Verificacion de que se leyeron todos los valores    |
| `min/max`      | Rango global mostrado en la leyenda                 |
| `mean/std`     | Stats mostradas en el pie de pagina                 |

Verificar con `--info` que los metadatos se leen correctamente:

```bash
python vis_activation.py layer_005_QLinearConv/output_activation.txt --info
```

Salida:
```
=======================================================
  METADATOS leidos del fichero
=======================================================
  shape   : [1, 32, 416, 416]          <- usado para reshape()
  dtype   : int8         <- tipo de dato de cada valor
  numel   : 5537792   <- N*C*H*W total de valores
  min     : -128.0
  max     : 104.0
  layout  : NCHW       <- detectado automaticamente
=======================================================
  Array reconstruido:
    arr.shape  = (1, 32, 416, 416)
    arr.dtype  = int8
    flat[0]    = -10  (primer valor del fichero)
    flat[-1]   = -18  (ultimo valor del fichero)
=======================================================
```

### Todas las opciones

```
python vis_activation.py <fichero.txt> [opciones]

Argumentos posicionales:
  fichero.txt             Ruta al fichero *_activation.txt, weights.txt o bias.txt

Opciones:
  --info                  Solo muestra metadatos del fichero, SIN generar imagen.
                          Util para verificar que shape/dtype se leen correctamente.

  --out <fichero.png>     Ruta del PNG de salida.
                          Por defecto: mismo directorio que el .txt, sufijo _grid.png

  --ch <N>                Muestra SOLO el canal N a resolucion completa (PNG individual).
                          Util para inspeccionar un canal concreto con detalle.
                          Ejemplo: --ch 3  ->  guarda output_activation_ch003.png

  --maxch <N>             Numero maximo de canales en el grid (default: 64).
                          Para tensores de 1024 canales, limita a los primeros N.
                          Ejemplo: --maxch 128

  --colormap <NOMBRE>     Paleta de colores. Opciones disponibles:
                            VIRIDIS (default) — azul-verde-amarillo, bueno para todo
                            INFERNO           — negro-rojo-amarillo, contraste alto
                            JET               — clasico azul-verde-rojo
                            HOT               — negro-rojo-blanco
                            COOL              — cyan-magenta
                            MAGMA             — negro-purpura-amarillo
                            PLASMA            — azul-purpura-amarillo
                            TURBO             — arcoiris mejorado
                            BONE              — escala de grises fria

  --nhwc                  Fuerza layout NHWC [N, H, W, C] aunque la deteccion
                          automatica diga NCHW. Usar si los canales salen mal.
```

### Ejemplos de uso (ejecutar desde golden/)

```bash
# Caso basico: grid de todos los canales
python ../../scripts/vis_activation.py layer_005_QLinearConv/output_activation.txt

# Solo ver metadatos sin generar imagen
python ../../scripts/vis_activation.py layer_005_QLinearConv/output_activation.txt --info

# Canal 3 a resolucion completa (416x416)
python ../../scripts/vis_activation.py layer_005_QLinearConv/output_activation.txt --ch 3

# Pesos del primer filtro (3x3 kernels, upscale a 128px)
python ../../scripts/vis_activation.py layer_005_QLinearConv/weights.txt

# Capa profunda con 1024 canales — mostrar 128
python ../../scripts/vis_activation.py layer_247_QLinearConcat/output_activation.txt --maxch 128

# Con colormap de alto contraste
python ../../scripts/vis_activation.py layer_007_QLinearConv/output_activation.txt --colormap INFERNO

# Guardar en fichero especifico
python ../../scripts/vis_activation.py layer_005_QLinearConv/output_activation.txt --out mi_analisis.png

# Capas GraphOutput (NHWC [1,52,52,255]) — layout detectado automaticamente
python ../../scripts/vis_activation.py layer_000_GraphOutput/output_activation.txt

# Desde fuera de la carpeta golden (ruta absoluta o relativa)
python workspace/scripts/vis_activation.py workspace/results/golden/layer_005_QLinearConv/output_activation.txt
```

### Layout auto-detectado

| Shape del tensor | Layout | Logica                                         |
|-----------------|--------|------------------------------------------------|
| [1, 32, 416, 416] | NCHW | C=32 < H=416, W=416 → canales en dim[1]        |
| [1, 64, 208, 208] | NCHW | C=64 < H=208, W=208 → canales en dim[1]        |
| [1, 52, 52, 255]  | NHWC | C=255 > H=52, W=52 → canales en dim[3]         |
| [32, 3, 3, 3]     | NCHW | Pesos: OC=32, IC=3, KH=3, KW=3 → dim[0]=filtros|

Si el layout se detecta mal, usar `--nhwc` para forzarlo.

### Archivos generados por el script

```
layer_005_QLinearConv/
├── output_activation.txt         <- datos originales (no modificado)
├── output_activation_grid.png    <- grid de 32 canales (generado por --default)
├── output_activation_ch003.png   <- canal 3 full-res  (generado por --ch 3)
├── weights_grid.png              <- grid de pesos      (sobre weights.txt)
└── ...
```

---

*Generado por `workspace/scripts/generate_golden.py` — imagen: cache_autobus.jpg*
