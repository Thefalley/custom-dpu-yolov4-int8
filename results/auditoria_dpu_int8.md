# Auditoría DPU INT8 para YOLOv4-416 en ZedBoard XC7Z020

Este documento describe con exactitud qué cálculos hace la DPU,
con qué anchos de bits, y cómo se gestiona la memoria.

Está dividido en 3 partes:
1. Hardware disponible (qué tiene el FPGA)
2. Operaciones de cálculo (qué hace cada primitiva, bit a bit)
3. Gestión de memoria (dónde se guarda cada dato y cuánto vive)


---


# PARTE 1: HARDWARE DISPONIBLE

## FPGA: XC7Z020 (Zynq-7000, 7-series)

| Recurso | Cantidad | Para qué lo usamos |
|---------|----------|-------------------|
| DSP48E1 | 80 | Multiplicaciones |
| BRAM (36Kb) | 60 | Weight buffer, line buffer |
| LUTs | 28,800 | Lógica, FSM, shifts |
| FFs | 53,600 | Registros de pipeline |
| DDR3 | 512 MB | Activaciones, pesos, salidas |

## DSP48E1: el multiplicador del FPGA

Cada DSP48E1 puede hacer UNA multiplicación por ciclo de reloj:
- Entrada A: máximo 25 bits
- Entrada B: máximo 18 bits
- Resultado: máximo 48 bits
- Operación: P = A × B + C (multiply-accumulate en 1 ciclo)

Cuando necesitamos multiplicar números más grandes (por ejemplo 32×30 bits),
hay que partir la multiplicación en trozos y usar varios DSPs:

```
Ejemplo: multiplicar acc(32 bits) × M0(30 bits)

Partir en trozos de 18 bits:
  acc = acc_H(14 bits) || acc_L(18 bits)
  M0  = M0_H(12 bits) || M0_L(18 bits)

4 multiplicaciones parciales (1 DSP cada una):
  DSP1: acc_L × M0_L  (18×18 bits)
  DSP2: acc_L × M0_H  (18×12 bits)
  DSP3: acc_H × M0_L  (14×18 bits)
  DSP4: acc_H × M0_H  (14×12 bits)

Combinar: resultado = DSP1 + (DSP2 + DSP3) << 18 + DSP4 << 36

Ciclos: mínimo 2 (multiplicar en paralelo + sumar parciales)
```


---


# PARTE 2: OPERACIONES DE CÁLCULO

Todas las operaciones son enteras. No hay float en el camino de datos del FPGA.
Los únicos floats están en el ARM al precomputar M0 y n (1 vez al cargar el modelo).

## 2.1 Convolucion (QLinearConv)

110 capas. El 93% del cálculo total. 30 mil millones de multiplicaciones por frame.

### Qué entra y qué sale

```
ENTRADA:
  Activación:  tensor int8 [1, C_IN, H_IN, W_IN]    (leído de DDR)
  Pesos:       tensor int8 [C_OUT, C_IN, KH, KW]     (leído de DDR)
  Bias:        vector int32 [C_OUT]                    (leído de DDR)
  Parámetros:  x_zp(int8), w_zp(int8), y_zp(int8), M0(uint30), n(uint6)

SALIDA:
  Activación:  tensor int8 [1, C_OUT, H_OUT, W_OUT]   (escrito en DDR)
```

### Qué hace paso a paso (para UN pixel de salida, UN filtro)

Hay 8 pasos. Los primeros 5 se repiten C_IN × KH × KW veces (el bucle MAC).
Los pasos 6-8 se hacen 1 vez al final.

**PASO 1 — Leer activación de DDR (int8)**

```
Si la posición (oh+kh-pad, ow+kw-pad) está dentro de la imagen:
  x_valor = leer_DDR(dirección)              tipo: int8, rango [-128, 127]
Si está fuera (padding):
  x_valor = x_zp                             tipo: int8
```

**PASO 2 — Restar zero point de activación (int8 → int9)**

```
x_shifted = x_valor - x_zp

  Entrada: int8 [-128, 127] menos int8 [-128, 60]
  Salida:  int9 [-188, 255]
  
  9 bits signed son necesarios porque 127 - (-128) = 255 no cabe en int8.
  
  Cuando x_valor era padding (= x_zp), x_shifted = 0.
  Así el padding no contribuye a la suma.
```

**PASO 3 — Leer peso del weight buffer (int8)**

```
w_valor = weight_buffer[oc, ic, kh, kw]      tipo: int8, rango [-128, 127]

En este modelo w_zp = 0 siempre, así que no hay resta.
```

**PASO 4 — Multiplicar activación × peso (int9 × int8 = int17)**

```
producto = x_shifted × w_valor

  Entrada: int9 [-255, 255] × int8 [-128, 127]
  Salida:  int17 [-32,640 .. 32,385]
  
  17 bits signed son suficientes.
  
  En FPGA: 1 DSP48E1 (cabe en 25×18).
  Esta es la ETAPA 1 del pipeline del MAC.
```

**PASO 5 — Acumular en int32 (int32 += int17)**

```
acc = acc + producto

  Se repite C_IN × KH × KW veces.
  
  Ejemplo capa 005 (C_IN=3, K=3×3): 27 acumulaciones
  Ejemplo capa 148 (C_IN=512, K=3×3): 4,608 acumulaciones
  
  Tamaño del acumulador por capa:
    C_IN=3:    max |acc| ≈ 901,000       usa 20 de 31 bits
    C_IN=32:   max |acc| ≈ 9,400,000     usa 24 de 31 bits
    C_IN=128:  max |acc| ≈ 37,600,000    usa 26 de 31 bits
    C_IN=512:  max |acc| ≈ 150,400,000   usa 28 de 31 bits
    C_IN=1024: max |acc| ≈ 300,700,000   usa 29 de 31 bits (margen: 7×)
  
  NO hay overflow para este modelo (C_IN max = 1024).
  
  En FPGA: esta es la ETAPA 2 del pipeline del MAC.
  Un sumador de 32 bits (carry chain).
```

**PASO 6 — Multiplicar acumulador × M0 (int32 × uint30 = int64)**

```
tmp = acc × M0

  acc: int32 (pero realmente usa 29 bits max para C_IN=1024)
  M0: uint30 (siempre ~2^30, por diseño de compute_multiplier_shift)
  
  Producto real: 29 + 30 = 59 bits
  Se almacena en int64 (63 bits útiles): margen de 4 bits.
  
  En FPGA: 4 DSP48E1 (multiplicación partida en 4 trozos).
  Mínimo 2 ciclos de reloj.
  Esta es la ETAPA 1 del pipeline del requantize.
```

**PASO 7 — Redondear y dividir (int64 → int32)**

```
tmp = tmp + 2^(n-1)          redondear (sumar medio bit)
tmp = tmp >> n               dividir por 2^n (shift derecha)

  n es entre 28 y 38 en este modelo (depende de las escalas).
  
  Después del shift: quedan 59 - 37 = 22 bits significativos.
  Cabe en int32 sobradamente.
  
  En FPGA: 
    Etapa 2 del requantize: suma int64 (redondeo)
    Etapa 3 del requantize: barrel shifter de 64 bits (shift variable)
    El barrel shifter de 64 bits es el componente más pesado.
    Usa 6 niveles de muxes 2:1 y consume ~400 LUTs.
```

**PASO 8 — Sumar zero point y saturar (int32 → int8)**

```
result = tmp + y_zp          sumar zero point de salida
result = clamp(result, -128, 127)    saturar a int8

  En FPGA: etapa 4 del requantize.
  Un sumador de 32 bits + 2 comparadores.
```

### Ejemplo numérico completo

Pixel (0,0) filtro 0 de la capa 005:

```
Configuración:
  C_IN=3, C_OUT=32, K=3×3, stride=1, pad=1
  x_zp=-128, w_zp=0, y_zp=-17
  M0=656,954,014, n=37

Pasos 1-5 (27 iteraciones MAC):
  acc empieza en bias[0] = 1623
  Solo 12 de los 27 productos son no-cero (los otros son padding):
    128 × (-12) = -1536    acc = 87
    128 × 11   = 1408     acc = 1495
    128 × (-5)  = -640     acc = 855
    128 × 7    = 896      acc = 1751
    128 × (-12) = -1536    acc = 215
    128 × 6    = 768      acc = 983
    128 × (-4)  = -512     acc = 471
    128 × 6    = 768      acc = 1239
    128 × (-5)  = -640     acc = 599
    128 × 3    = 384      acc = 983
    128 × (-2)  = -256     acc = 727
    128 × 5    = 640      acc = 1367
  
  Acumulador final: 1367

Paso 6:  1367 × 656,954,014 = 897,956,137,138       (40 bits, en int64)
Paso 7:  + 2^36 = 966,675,613,874
         >> 37 = 7                                    (22 bits → 3 bits)
Paso 8:  7 + (-17) = -10
         clamp(-10) = -10                             (int8)

Resultado: -10 ✓ (coincide con golden de ONNX Runtime)
```

### Señales en el hardware

| Señal | Bits | Tipo | Dónde |
|-------|------|------|-------|
| x de DDR | 8 | int8 | entrada MAC |
| x_zp | 8 | int8 | registro config |
| x_shifted | 9 | int9 signed | calculado antes del MAC |
| w de weight buffer | 8 | int8 | entrada MAC |
| producto | 17 | int17 signed | etapa 1 MAC (DSP48) |
| acumulador | 32 | int32 signed | etapa 2 MAC (sumador) |
| bias | 32 | int32 signed | precargado |
| M0 | 30 | uint30 (en reg 32) | registro config |
| n_shift | 6 | uint6 | registro config |
| acc × M0 | 59 | int64 (reales) | etapa 1 requantize (4 DSPs) |
| redondeo | 59 | int64 | etapa 2 requantize (sumador) |
| shift | 22 | int32 (reales) | etapa 3 requantize (barrel shifter) |
| y_zp | 8 | int8 | registro config |
| salida | 8 | int8 | etapa 4 requantize |

### DSPs necesarios

| Componente | DSPs | Por qué |
|------------|------|---------|
| MAC (int9 × int8) × 32 paralelo | 32 | 1 DSP por filtro, 32 filtros |
| Requantize (int32 × uint30) | 4 | multiplicación partida en 4 |
| Total para Conv | 36 | de 80 disponibles (45%) |


---


## 2.2 LeakyReLU (QLinearLeakyRelu)

107 capas. Siempre después de una Conv. No necesita pesos.

### Qué entra y qué sale

```
ENTRADA:  tensor int8 [1, C, H, W]    (de DDR)
SALIDA:   tensor int8 [1, C, H, W]    (a DDR, misma forma)
Parámetros: x_zp, y_zp, M0_pos, n_pos, M0_neg, n_neg
```

### Qué hace (para UN valor)

```
1. Restar zero point:
     x_shifted = x - x_zp                    int8 → int9 [-255..255]

2. Decidir rama:
     si x >= x_zp → rama POSITIVA (pendiente ~1-3×)
     si x <  x_zp → rama NEGATIVA (pendiente ~0.1-0.3×)

3. Multiplicar por la escala de la rama elegida:
     POSITIVA: tmp = x_shifted × M0_pos      int9 × uint30 = int40
     NEGATIVA: tmp = x_shifted × M0_neg      int9 × uint30 = int40

4. Redondear + shift:
     tmp = (tmp + 2^(n-1)) >> n               int40 → int32

5. Sumar y_zp + saturar:
     result = tmp + y_zp                      int32 → int8
     result = clamp(result, -128, 127)
```

### DSPs necesarios

| Componente | DSPs | Por qué |
|------------|------|---------|
| Multiplicación positiva (int9 × uint30) | 2 | 9+30=39 bits, 2 DSPs |
| Multiplicación negativa (int9 × uint30) | 2 | paralelo a la positiva |
| Total para LeakyReLU | 4 | se pueden compartir con requantize |

Pipeline: 6 etapas (6 ciclos de latencia).


---


## 2.3 Add (QLinearAdd)

23 capas. Para skip connections (conexiones residuales).

### Qué entra y qué sale

```
ENTRADA:  tensor A int8 [1, C, H, W]   (de DDR, rama principal)
          tensor B int8 [1, C, H, W]   (de DDR, skip connection)
SALIDA:   tensor int8 [1, C, H, W]     (a DDR)
Parámetros: a_zp, b_zp, y_zp, M0_a, M0_b, n (compartido)
```

### Qué hace (para UN valor)

```
1. Restar zero points:
     a_shifted = A - a_zp                    int8 → int9
     b_shifted = B - b_zp                    int8 → int9

2. Multiplicar cada uno por su escala (EN PARALELO):
     tmp_a = a_shifted × M0_a                int9 × uint30 = int40
     tmp_b = b_shifted × M0_b                int9 × uint30 = int40

3. Sumar SIN REDONDEAR (precisión completa):
     combined = tmp_a + tmp_b                int64

4. UN solo redondeo + shift:
     result = (combined + 2^(n-1)) >> n      int64 → int32

5. Sumar y_zp + saturar:
     result = result + y_zp                  int32 → int8
     result = clamp(result, -128, 127)
```

**Por qué un solo shift:** Si redondeáramos tmp_a y tmp_b por separado y
luego sumáramos, tendríamos 2 errores de redondeo (±0.5 cada uno = ±1 total).
Con un solo shift al final, solo hay 1 error de ±0.5.

Para que esto funcione, M0_a y M0_b usan el MISMO n.

### DSPs necesarios

| Componente | DSPs |
|------------|------|
| tmp_a (int9 × uint30) | 2 |
| tmp_b (int9 × uint30) | 2 |
| Total para Add | 4 |

Pipeline: 6 etapas.


---


## 2.4 Concat (QLinearConcat)

10 capas. Pegar canales de dos tensores.

```
Cada tensor se requantiza independientemente (1 multiply_shift cada uno).
Luego se concatenan por el eje de canales.
Si A tiene 64 canales y B tiene 64 → salida tiene 128 canales.

No hay suma entre A y B. Son independientes.
```

DSPs: 4 (2 por tensor, se pueden reusar secuencialmente).

---


## 2.5 MaxPool

3 capas (solo en el bloque SPP). Kernel 5×5, 9×9, 13×13.

```
Para cada pixel: buscar el máximo en la ventana.
Solo comparaciones int8. Cero multiplicaciones. Cero DSPs.
```

---


## 2.6 Resize (nearest neighbor 2×)

2 capas (en el neck FPN).

```
Cada pixel se duplica en un bloque 2×2.
Solo copia de datos. Cero cálculo. Cero DSPs.
```


---


# PARTE 3: GESTIÓN DE MEMORIA

## 3.1 El problema: la red no es lineal

En una red lineal (capa 1 → capa 2 → capa 3 → ...) bastaría con 2 buffers
(ping-pong): la capa N lee de A y escribe en B, la capa N+1 lee de B y escribe en A.

YOLOv4 NO es lineal. Tiene bifurcaciones donde una activación se necesita
mucho más adelante. La activación hay que guardarla en DDR hasta que se use.

## 3.2 Las 11 activaciones que hay que guardar

Estas son las activaciones cuya salida se necesita en una capa MUY posterior:

| # | Capa | Se usa en | Espera | Bytes | Forma | Motivo |
|---|------|-----------|--------|-------|-------|--------|
| 1 | 11 | 17 | 6 capas | 2,769 KB | 64ch × 208×208 | CSP1: skip → Add |
| 2 | 12 | 20 | 8 capas | 2,769 KB | 64ch × 208×208 | CSP1: branch → Concat |
| 3 | 27 | 33 | 6 capas | 676 KB | 64ch × 104×104 | CSP2: skip → Add |
| 4 | 28 | 41 | 13 capas | 676 KB | 64ch × 104×104 | CSP2: branch → Concat |
| 5 | 48 | 92 | 44 capas | 338 KB | 128ch × 52×52 | CSP8: branch → Concat |
| **6** | **98** | **214** | **116 capas** | **338 KB** | **128ch × 52×52** | **FPN: backbone → head 52** |
| 7 | 101 | 145 | 44 capas | 169 KB | 256ch × 26×26 | CSP8: branch → Concat |
| 8 | 151 | 200 | 49 capas | 169 KB | 256ch × 26×26 | FPN: backbone → neck |
| 9 | 154 | 178 | 24 capas | 85 KB | 512ch × 13×13 | CSP4: branch → Concat |
| 10 | 196 | 247 | 51 capas | 85 KB | 512ch × 13×13 | PAN: SPP → head 13 |
| 11 | 210 | 229 | 19 capas | 169 KB | 256ch × 26×26 | PAN: FPN → PAN |

La capa 98 es la peor: su activación se guarda durante 116 capas (desde la capa 98
hasta la capa 214). Pero solo ocupa 338 KB — las activaciones de larga vida son pequeñas.

Las activaciones grandes (2.7 MB cada una, capas 11 y 12) se usan rápido (6-8 capas).

## 3.3 Máximo de activaciones vivas simultáneamente

El pico es 5 activaciones guardadas al mismo tiempo, alrededor de la capa 160:
- Capa 98: 338 KB (esperando 54 capas más)
- Capa 151: 169 KB (esperando 40 capas más)
- Capa 154: 85 KB (esperando 18 capas más)
- Capa 155: 85 KB (skip del residual actual)
- Capa 160: 85 KB (skip del residual actual)

Total simultáneo: 762 KB.

## 3.4 Layout de DDR

```
┌──────────────────────────────────┐
│ PING (workspace A)    5.28 MB   │ capa N lee de aquí
├──────────────────────────────────┤
│ PONG (workspace B)    5.28 MB   │ capa N escribe aquí
├──────────────────────────────────┤
│ SAVE SLOT 1           2.77 MB   │ skip connection más grande
├──────────────────────────────────┤
│ SAVE SLOT 2           338 KB    │ skip connection 2
├──────────────────────────────────┤
│ SAVE SLOT 3           169 KB    │ skip connection 3
├──────────────────────────────────┤
│ SAVE SLOT 4           85 KB     │ skip connection 4
├──────────────────────────────────┤
│ SAVE SLOT 5           85 KB     │ skip connection 5
├──────────────────────────────────┤
│ HEAD 52×52            689 KB    │ salida detección grande
├──────────────────────────────────┤
│ HEAD 26×26            172 KB    │ salida detección mediana
├──────────────────────────────────┤
│ HEAD 13×13            43 KB     │ salida detección pequeña
├──────────────────────────────────┤
│ PESOS                 61.3 MB   │ todos los pesos (cargados 1 vez)
└──────────────────────────────────┘
TOTAL: ~76 MB de 512 MB (15%)
```

## 3.5 Secuencia de save/restore

El ARM gestiona qué save slot usar para cada skip connection:

```
Capa  5-10: ping-pong normal
Capa 11:    output → SAVE_1 (guardar 2.77 MB, se usa en capa 17)
Capa 12:    output → SAVE_2 (guardar 2.77 MB, se usa en capa 20)
Capa 13-16: ping-pong normal
Capa 17:    Add(SAVE_1, PONG) → PING          liberar SAVE_1
Capa 18-19: ping-pong normal
Capa 20:    Concat(PONG, SAVE_2) → PING       liberar SAVE_2
Capa 21-27: ping-pong normal
Capa 27:    output → SAVE_1 (reusar, 676 KB)
Capa 28:    output → SAVE_2 (reusar, 676 KB)
...
Capa 48:    output → SAVE_1 (338 KB, vive 44 capas)
Capa 92:    Concat(PONG, SAVE_1) → PING       liberar SAVE_1
Capa 98:    output → SAVE_1 (338 KB, vive 116 capas — el más largo)
Capa 101:   output → SAVE_2 (169 KB)
...
Capa 214:   Concat(PONG, SAVE_1) → PING       liberar SAVE_1 (¡116 capas después!)
...
```

Los save slots se reusan: cuando se libera uno, se puede usar para otra skip connection.
El máximo simultáneo es 5 slots.

## 3.6 Dato clave

Las activaciones más grandes (2.77 MB) viven poco (6-8 capas).
Las que viven más (116 capas) son pequeñas (338 KB).

Esto es favorable: no necesitamos mucha DDR para los save slots,
y las transferencias grandes (ping-pong) son frecuentes pero cortas.
