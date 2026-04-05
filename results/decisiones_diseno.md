# Decisiones de Diseño — DPU INT8 YOLOv4-416 ZedBoard

Registro de todas las decisiones técnicas tomadas durante el desarrollo.
Cada decisión incluye: qué se decidió, por qué, qué alternativas había,
y si hay riesgos conocidos.


---


## D01: Ancho de x_shifted (activación - zero_point)

**Decisión:** Usar int9 (9 bits signed) para `x - x_zp`.

**Por qué:** `x` es int8 [-128,127] y `x_zp` es int8 [-128,60] en este modelo.
La resta puede dar [-188, 255] que no cabe en int8 pero sí en int9 [-256,255].

**Alternativas:**
- int8: overflow, resultados incorrectos
- int16: funciona pero desperdicia 7 bits
- int32: como hace el Python, siempre seguro pero desperdicia 23 bits

**Riesgo:** Si otro modelo tiene `x_zp` fuera de [-128,127], la resta podría
necesitar int10. Pero x_zp siempre es int8 por definición de ONNX.

**Estado:** CORRECTO. Verificado en las 110 capas Conv del modelo.


---


## D02: w_zp siempre es 0

**Decisión:** No restar w_zp en el hardware. El peso entra directamente como int8.

**Por qué:** En las 110 capas Conv de este modelo, w_zp = 0 siempre.
Esto simplifica el MAC: no necesita resta en la rama de pesos.

**Riesgo:** Si otro modelo tiene w_zp ≠ 0, el hardware no funcionaría.
Habría que añadir la resta (int8 → int9 también para pesos).

**Estado:** CORRECTO para este modelo. Documentada la limitación.


---


## D03: MAC en 1 ciclo (DSP48) vs 2 etapas

**Decisión:** Pipeline de 2 etapas: etapa 1 multiplica, etapa 2 acumula.

**Por qué:** No depender de que Vivado infiera DSP48E1 correctamente.
Si la multiplicación y la suma están en el mismo ciclo y Vivado no usa DSP48,
el path combinacional (multiplicador + sumador 32 bits) no cierra timing.

**Alternativa descartada:** `(* use_dsp = "yes" *)` para forzar DSP48.
Funciona pero dependemos de Vivado. Si cambiamos de FPGA o herramienta, falla.

**Impacto:** El conv_engine tiene 4+ ciclos entre pulsos de MAC, así que
la latencia de 2 ciclos cabe sin cambios en la FSM. Solo se añadió
MAC_DONE_WAIT2 para esperar el último producto.

**Estado:** CORRECTO. Todos los tests PASS.


---


## D04: Multiplicación 32×30 del requantize

**Decisión:** Hacerla en 1 etapa de pipeline y verificar timing en Vivado.

**Por qué:** El DSP48E1 del XC7Z020 hace 25×18 bits. Para 32×30 necesita
4 DSPs (4 productos parciales). Vivado los encadena automáticamente.

**Riesgo:** Si Vivado no puede cerrar timing en 1 ciclo a 100 MHz,
hay que partir en 2 sub-etapas (productos parciales → suma parciales).
Esto añadiría 1 ciclo al pipeline del requantize (de 4 a 5 ciclos).

**TODO:** Verificar en Vivado. Si falla, partir la etapa 1 del requantize.

**Estado:** PENDIENTE de verificación en síntesis.


---


## D05: Barrel shifter variable de 64 bits

**Decisión:** Shift variable `>>> n` donde n es de 6 bits (0..63),
aplicado a un valor de 64 bits. Implementado como lógica combinacional
en 1 etapa de pipeline.

**Por qué:** n es constante por capa (no cambia durante la ejecución).
Un barrel shifter de 64 bits tiene 6 niveles de muxes 2:1, que consume
~400 LUTs. A 100 MHz (10 ns) debería caber.

**Riesgo:** Si el path es demasiado largo, hay que partir en 2 etapas:
shift por bits altos (0/8/16/24/32/40/48/56) y shift por bits bajos (0..7).

**TODO:** Verificar en Vivado.

**Estado:** PENDIENTE de verificación en síntesis.


---


## D06: qlinear_add — n compartido con n = min(n_a, n_b)

**Decisión:** Usar `n = min(n_a, n_b)` para que ambos M0 compartan
el mismo shift y la suma se haga en int64 con un solo redondeo al final.

**Contexto:** El modelo ONNX NO define M0 ni n. Solo tiene escalas float.
La conversión de float a (M0, n) enteros es NUESTRA decisión de diseño.

**Historial:**
1. Primero usamos `n = max(n_a, n_b)`: daba 0 errores contra golden,
   pero M0 podía superar 2^31 en 2 capas (107, 142) → overflow en int32.
2. Luego probamos n independiente (dos multiply_shift separados):
   daba ~20% de valores con ±1 de error contra golden.
3. Finalmente `n = min(n_a, n_b)`: 0 errores contra golden en este modelo,
   M0 siempre ≤ 2^30, cabe en int32.

**Por qué n=min funciona:** Con n más pequeño, el M0 del operando con n
más grande se reduce (pierde 1-2 bits de precisión). Pero como los M0
siguen teniendo ~28-30 bits de precisión, el error de aproximación es
~4×10⁻⁹, muy lejos de una frontera de redondeo. La probabilidad de
que un valor caiga exactamente en ±10⁻⁸ de un 0.5 es ~2×10⁻⁸ por valor.
Con 8.6M valores, esperamos ~0.17 errores → estadísticamente 0.

**RIESGO CONOCIDO:** Esto NO es una garantía matemática. Con escalas
adversariales (ej: ratio_a=0.15, ratio_b=0.6) se producen ~5% de errores
de ±1. Esto pasa cuando las escalas son fracciones racionales simples
(3/20, 12/20) que hacen que la suma caiga frecuentemente en valores
exactos de 0.5.

En la práctica, las escalas de redes neuronales cuantizadas son números
irracionales (vienen de entrenamiento con gradiente) y el riesgo es bajo.

**Si se detectan errores en otro modelo:**
- Verificar si los errores son ±1 (aceptable para DPU)
- Si son mayores, usar n independiente (opción 2) y aceptar ~20% de ±1
- O ampliar M0 a 33 bits en el hardware (cambio menor)

**Estado:** CORRECTO para este modelo (0/8.6M errores). Riesgo documentado.


---


## D07: DDR lectura registrada (1 ciclo de latencia)

**Decisión:** El modelo DDR usa `always_ff` para la lectura:
```
if (rd_en) rd_data <= mem[rd_addr];
```
Latencia: dato disponible 1 ciclo después de poner la dirección.

**Por qué:** Lectura combinacional (`assign rd_data = mem[rd_addr]`)
causaba problemas de timing con la FSM: los non-blocking de la FSM
y del DDR se resolvían en el mismo timestep, creando carreras.

Con lectura registrada, la FSM necesita 3 estados por lectura DDR:
EMIT (poner dirección) → WAIT (1 ciclo) → CAPTURE (leer dato).

**Impacto:** Cada lectura DDR tarda 3 ciclos en vez de 1.
Para un MAC step: ADDR_CALC + EMIT + WAIT_DDR + CAPTURE + FIRE = 5 ciclos.

**Estado:** CORRECTO. Más lento pero determinista y sintetizable.


---


## D08: Ping-pong + save slots para skip connections

**Decisión:** Usar 2 buffers ping-pong + 5 save slots en DDR.

**Por qué:** YOLOv4 tiene 11 skip connections donde una activación
se necesita 6-116 capas después. Ping-pong simple no funciona.

**Layout DDR:**
- Ping-pong: 2 × 5.28 MB = 10.56 MB
- Save slots: 5 × variable = 3.44 MB max
- Heads: 3 × variable = 0.9 MB
- Pesos: 61.3 MB
- Total: ~76 MB de 512 MB (15%)

**El ARM gestiona los save slots:** Antes de cada capa, el ARM decide
si la salida va a ping-pong normal o a un save slot, y configura
las direcciones DDR correspondientes.

**Estado:** DISEÑADO. No implementado aún en el hardware (el conv_engine
actual usa direcciones fijas del testbench).


---


## D09: LeakyReLU y elem_add — pipeline de 6 etapas

**Decisión:** Separar cada operación pesada en su propia etapa registrada.

**Regla:** Máximo 1 operación pesada entre registros.
- Multiplicación: 1 etapa
- Suma int64: 1 etapa
- Barrel shifter: 1 etapa
- Mux + suma int32: 1 etapa
- Comparación (clamp): 1 etapa

**LeakyReLU: 6 etapas**
```
s1: x - x_zp (resta int32)
s2: x_shifted × M0_pos, x_shifted × M0_neg (2 multiplicaciones paralelo)
s3: + 2^(n-1) redondeo (suma int64)
s4: >>> n shift (barrel shifter)
s5: mux(pos/neg) + y_zp (mux + suma)
s6: clamp (comparaciones)
```

**elem_add: 6 etapas**
```
s1: a - a_zp, b - b_zp (2 restas)
s2: × M0_a, × M0_b (2 multiplicaciones paralelo)
s3: temp_a + temp_b (suma int64)
s4: + 2^(n-1) redondeo (suma int64)
s5: >>> n shift (barrel shifter)
s6: + y_zp + clamp
```

**Estado:** CORRECTO. Todos los tests PASS.


---


## D10: WB_SIZE y w_total — anchos para capas grandes

**Decisión:** Weight buffer de 32,768 entradas. w_total e w_idx de 20 bits.

**Por qué:** La versión anterior tenía WB_SIZE=1024 y w_total de 10 bits.
Para C_IN=256, C_OUT=32, K=3×3: pesos = 32×256×9 = 73,728 → overflow 10 bits.

**Riesgo:** WB_SIZE=32,768 sigue siendo insuficiente para las capas más
grandes del modelo (capa 148: 32×512×9 = 147,456 pesos por tile).
Se necesita tiling de canales de entrada (IC_CHUNK) para capas grandes.

**TODO:** Implementar tiling IC en el conv_engine.

**Estado:** PARCIAL. Funciona para capas pequeñas. Capas grandes necesitan tiling.


---


## D11: Direcciones DDR — multiplicaciones separadas

**Decisión:** Separar el cálculo de direcciones DDR (que tenía 3
multiplicaciones en 1 ciclo) en una etapa dedicada MAC_ADDR_CALC.

**Por qué:** `addr = base + ic*H*W + ih*W + iw` encadena 3 multiplicaciones.
A 100 MHz esto no cierra timing.

**Riesgo:** Sigue habiendo multiplicaciones en MAC_ADDR_CALC y en
RQ_CAPTURE (para la dirección de escritura). En una versión final,
hay que reemplazar TODAS las multiplicaciones de direcciones con
contadores incrementales.

**TODO:** Reemplazar multiplicaciones con contadores en MAC_ADDR_CALC
y RQ_CAPTURE.

**Estado:** PARCIAL. Separado en etapa dedicada pero aún usa multiplicaciones.
