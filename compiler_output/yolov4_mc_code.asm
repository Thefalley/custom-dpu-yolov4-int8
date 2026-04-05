; YOLOv4 INT8 — Pseudo-ensamblador DPU (ISA0 DPUCZDX8G)
; Cada CONVINIT va seguido de LOAD(input)+LOAD(weights)+CONV+SAVE
; shift_cut: desplazamiento aritmético del acumulador int32 → int8
; shift_bias: escala del bias int32

; ── Capa   0: 3→32 kernel=[3, 3] stride=[1, 1]   
;    pos_x=8 pos_w=2 pos_y=2
;    shift_cut=-8 (exacto=7.7088) shift_bias=10
;    PoT err: x=0.39% w=18.98% y=1.25%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-128 y_zp=-17
  LOAD       reg_id=0 channel=3  ; input int8
  LOAD       reg_id=1 channel=32 ; weights int8 (offset=0 bytes)
  LOAD       reg_id=1 channel=32 ; bias int32
  CONV       c_in=3 c_out=32
  SAVE       reg_id=2 channel=32  ; output int8

; ── Capa   1: 32→64 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=7.6308) shift_bias=10
;    PoT err: x=18.91% w=3.57% y=0.99%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-110 y_zp=20
  LOAD       reg_id=0 channel=32  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=864 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=32 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   2: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.7828) shift_bias=10
;    PoT err: x=6.09% w=29.15% y=20.37%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-97 y_zp=7
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=19296 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   3: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.4817) shift_bias=10
;    PoT err: x=6.09% w=3.13% y=26.4%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-97 y_zp=26
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=23392 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   4: 64→32 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=2
;    shift_cut=-9 (exacto=8.0618) shift_bias=11
;    PoT err: x=24.11% w=11.5% y=28.68%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-102 y_zp=4
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=32 ; weights int8 (offset=27488 bytes)
  LOAD       reg_id=1 channel=32 ; bias int32
  CONV       c_in=64 c_out=32
  SAVE       reg_id=2 channel=32  ; output int8

; ── Capa   5: 32→64 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=2
;    shift_cut=-9 (exacto=8.6351) shift_bias=11
;    PoT err: x=20.49% w=20.61% y=23.18%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-103 y_zp=20
  LOAD       reg_id=0 channel=32  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=29536 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=32 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   6: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=7.5285) shift_bias=10
;    PoT err: x=14.35% w=26.14% y=12.28%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-102 y_zp=24
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=47968 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   7: 128→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=7.655) shift_bias=10
;    PoT err: x=5.23% w=17.2% y=0.33%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-95 y_zp=3
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=52064 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=128 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa   8: 64→128 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=9 pos_y=2
;    shift_cut=-10 (exacto=9.3008) shift_bias=12
;    PoT err: x=7.3% w=14.56% y=28.59%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-10 shift_bias=12 act=LEAKYRELU x_zp=-104 y_zp=1
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=60256 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=64 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa   9: 128→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.6989) shift_bias=10
;    PoT err: x=18.01% w=8.18% y=21.36%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-104 y_zp=60
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=133984 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=128 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  10: 128→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.6679) shift_bias=10
;    PoT err: x=18.01% w=12.8% y=16.21%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-104 y_zp=-1
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=142176 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=128 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  11: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.5802) shift_bias=11
;    PoT err: x=17.43% w=24.3% y=18.91%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-72 y_zp=1
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=150368 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  12: 64→64 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.9978) shift_bias=12
;    PoT err: x=9.42% w=24.13% y=36.02%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-104 y_zp=10
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=154464 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  13: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.9824) shift_bias=11
;    PoT err: x=15.32% w=0.85% y=13.55%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-86 y_zp=2
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=191328 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  14: 64→64 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=2
;    shift_cut=-10 (exacto=9.037) shift_bias=12
;    PoT err: x=20.26% w=27.13% y=13.26%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=12 act=LEAKYRELU x_zp=-104 y_zp=-3
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=195424 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  15: 64→64 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.4353) shift_bias=10
;    PoT err: x=1.25% w=2.21% y=25.36%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-105 y_zp=-11
  LOAD       reg_id=0 channel=64  ; input int8
  LOAD       reg_id=1 channel=64 ; weights int8 (offset=232288 bytes)
  LOAD       reg_id=1 channel=64 ; bias int32
  CONV       c_in=64 c_out=64
  SAVE       reg_id=2 channel=64  ; output int8

; ── Capa  16: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=8.1252) shift_bias=10
;    PoT err: x=27.41% w=2.3% y=14.14%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-108 y_zp=10
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=236384 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  17: 128→256 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.6882) shift_bias=11
;    PoT err: x=11.46% w=32.18% y=8.56%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-101 y_zp=-8
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=252768 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=128 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  18: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.9218) shift_bias=11
;    PoT err: x=20.58% w=21.3% y=1.71%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-107 y_zp=8
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=547680 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  19: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.4704) shift_bias=12
;    PoT err: x=20.58% w=23.74% y=29.06%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-107 y_zp=13
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=580448 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  20: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.5946) shift_bias=12
;    PoT err: x=40.96% w=2.71% y=9.19%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-100 y_zp=6
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=613216 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  21: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=9 pos_y=4
;    shift_cut=-10 (exacto=9.8332) shift_bias=14
;    PoT err: x=13.76% w=13.89% y=16.63%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=14 act=LEAKYRELU x_zp=-103 y_zp=0
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=629600 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  22: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.003) shift_bias=12
;    PoT err: x=11.82% w=12.24% y=2.08%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-105 y_zp=-8
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=777056 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  23: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=9 pos_y=4
;    shift_cut=-10 (exacto=9.6795) shift_bias=14
;    PoT err: x=15.03% w=19.12% y=14.19%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=14 act=LEAKYRELU x_zp=-107 y_zp=12
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=793440 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  24: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.6779) shift_bias=11
;    PoT err: x=9.5% w=23.53% y=15.45%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-99 y_zp=58
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=940896 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  25: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.5193) shift_bias=12
;    PoT err: x=23.34% w=1.99% y=12.23%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-74 y_zp=1
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=957280 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  26: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.4102) shift_bias=11
;    PoT err: x=10.66% w=34.21% y=11.77%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-101 y_zp=-18
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1104736 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  27: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.901) shift_bias=11
;    PoT err: x=8.82% w=37.86% y=34.63%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-110 y_zp=-18
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1121120 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  28: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=4
;    shift_cut=-7 (exacto=7.4797) shift_bias=11
;    PoT err: x=17.43% w=22.77% y=27.3%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-104 y_zp=15
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1268576 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  29: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=7 pos_y=3
;    shift_cut=-9 (exacto=8.5846) shift_bias=12
;    PoT err: x=26.65% w=26.08% y=23.35%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-99 y_zp=12
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1284960 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  30: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.4158) shift_bias=11
;    PoT err: x=33.88% w=2.71% y=3.09%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-106 y_zp=-33
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1432416 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  31: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.358) shift_bias=12
;    PoT err: x=22.51% w=25.96% y=10.48%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-114 y_zp=7
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1448800 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  32: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=4
;    shift_cut=-7 (exacto=8.0151) shift_bias=11
;    PoT err: x=25.15% w=18.6% y=26.56%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-101 y_zp=1
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1596256 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  33: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.75) shift_bias=11
;    PoT err: x=34.78% w=10.09% y=11.77%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-104 y_zp=2
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1612640 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  34: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.2599) shift_bias=11
;    PoT err: x=16.63% w=40.91% y=37.26%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-99 y_zp=17
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1760096 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  35: 128→128 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.8761) shift_bias=11
;    PoT err: x=40.93% w=11.12% y=14.68%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-98 y_zp=-8
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1776480 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  36: 128→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.3956) shift_bias=10
;    PoT err: x=7.88% w=16.0% y=18.77%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-98 y_zp=-9
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=1923936 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=128 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  37: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.845) shift_bias=10
;    PoT err: x=40.13% w=2.84% y=19.78%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-107 y_zp=-16
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=1940320 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  38: 256→512 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=9 pos_y=3
;    shift_cut=-9 (exacto=9.046) shift_bias=12
;    PoT err: x=32.85% w=10.55% y=15.1%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-109 y_zp=-16
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=2005856 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  39: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.1893) shift_bias=10
;    PoT err: x=32.85% w=13.15% y=31.83%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-109 y_zp=-9
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=3185504 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  40: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.6074) shift_bias=12
;    PoT err: x=4.97% w=17.48% y=26.72%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-110 y_zp=-7
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=3218272 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  41: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.8959) shift_bias=12
;    PoT err: x=4.97% w=8.05% y=10.36%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-110 y_zp=21
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=3349344 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  42: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=4
;    shift_cut=-7 (exacto=7.5102) shift_bias=11
;    PoT err: x=16.41% w=12.61% y=7.96%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-97 y_zp=-1
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=3480416 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  43: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=10 pos_y=4
;    shift_cut=-11 (exacto=10.0948) shift_bias=15
;    PoT err: x=16.73% w=21.03% y=23.16%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-11 shift_bias=15 act=LEAKYRELU x_zp=-105 y_zp=14
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=3545952 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  44: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=4
;    shift_cut=-7 (exacto=7.7477) shift_bias=11
;    PoT err: x=20.03% w=37.8% y=1.49%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-95 y_zp=3
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=4135776 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  45: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=4
;    shift_cut=-9 (exacto=8.9524) shift_bias=13
;    PoT err: x=8.23% w=2.89% y=2.41%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-104 y_zp=20
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=4201312 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  46: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=4
;    shift_cut=-7 (exacto=7.2532) shift_bias=11
;    PoT err: x=21.86% w=20.68% y=18.9%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-93 y_zp=37
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=4791136 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  47: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=3
;    shift_cut=-10 (exacto=9.1652) shift_bias=13
;    PoT err: x=2.71% w=20.23% y=38.42%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=13 act=LEAKYRELU x_zp=-88 y_zp=11
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=4856672 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  48: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=7.9699) shift_bias=12
;    PoT err: x=22.68% w=28.89% y=10.92%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-92 y_zp=-4
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=5446496 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  49: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=3
;    shift_cut=-10 (exacto=9.1538) shift_bias=13
;    PoT err: x=20.64% w=3.36% y=37.88%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=13 act=LEAKYRELU x_zp=-106 y_zp=-5
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=5512032 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  50: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.1951) shift_bias=12
;    PoT err: x=1.48% w=18.66% y=2.12%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-99 y_zp=15
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=6101856 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  51: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=4
;    shift_cut=-9 (exacto=9.198) shift_bias=13
;    PoT err: x=2.79% w=9.9% y=19.26%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-99 y_zp=4
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=6167392 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  52: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=7.7658) shift_bias=12
;    PoT err: x=12.89% w=13.34% y=11.2%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-97 y_zp=19
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=6757216 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  53: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=7 pos_y=3
;    shift_cut=-9 (exacto=9.2417) shift_bias=12
;    PoT err: x=7.75% w=6.52% y=16.9%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-97 y_zp=-43
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=6822752 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  54: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=9 pos_y=3
;    shift_cut=-9 (exacto=8.3164) shift_bias=12
;    PoT err: x=2.82% w=25.89% y=22.38%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-105 y_zp=-2
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=7412576 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  55: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=2
;    shift_cut=-9 (exacto=8.8512) shift_bias=11
;    PoT err: x=10.32% w=13.04% y=6.36%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-105 y_zp=-57
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=7478112 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  56: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=2 pos_w=9 pos_y=3
;    shift_cut=-8 (exacto=7.3835) shift_bias=11
;    PoT err: x=14.51% w=16.08% y=9.99%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-117 y_zp=-54
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=8067936 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  57: 256→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.7686) shift_bias=11
;    PoT err: x=25.41% w=14.0% y=0.17%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-118 y_zp=-20
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=8133472 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  58: 256→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=2 pos_w=9 pos_y=3
;    shift_cut=-8 (exacto=7.6752) shift_bias=11
;    PoT err: x=14.27% w=26.36% y=20.93%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-118 y_zp=-43
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=8723296 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=256 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  59: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.23) shift_bias=11
;    PoT err: x=13.06% w=21.67% y=24.49%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-116 y_zp=-20
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=8788832 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  60: 512→1024 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=9 pos_y=3
;    shift_cut=-9 (exacto=8.836) shift_bias=12
;    PoT err: x=21.75% w=8.56% y=24.74%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-111 y_zp=40
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=9050976 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa  61: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=8.2131) shift_bias=10
;    PoT err: x=21.75% w=25.2% y=31.5%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-111 y_zp=18
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=13769568 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  62: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=5 pos_w=7 pos_y=4
;    shift_cut=-8 (exacto=8.3549) shift_bias=12
;    PoT err: x=23.29% w=22.24% y=26.68%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-87 y_zp=22
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=13900640 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  63: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=5 pos_w=7 pos_y=4
;    shift_cut=-8 (exacto=8.0336) shift_bias=12
;    PoT err: x=23.29% w=2.37% y=26.83%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-87 y_zp=2
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=14424928 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  64: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=9.3391) shift_bias=12
;    PoT err: x=35.25% w=24.8% y=19.6%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-104 y_zp=-5
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=14949216 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  65: 512→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=10 pos_y=4
;    shift_cut=-10 (exacto=9.3322) shift_bias=14
;    PoT err: x=29.06% w=10.2% y=1.2%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=14 act=LEAKYRELU x_zp=-106 y_zp=1
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=15211360 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  66: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.5558) shift_bias=11
;    PoT err: x=35.54% w=27.47% y=17.53%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-103 y_zp=8
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=17570656 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  67: 512→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=9 pos_y=4
;    shift_cut=-9 (exacto=8.7908) shift_bias=13
;    PoT err: x=12.72% w=26.98% y=4.85%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-102 y_zp=33
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=17832800 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  68: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.6902) shift_bias=12
;    PoT err: x=31.8% w=12.27% y=8.3%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-99 y_zp=43
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=20192096 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  69: 512→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=4
;    shift_cut=-9 (exacto=8.806) shift_bias=13
;    PoT err: x=15.47% w=14.2% y=13.34%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-85 y_zp=11
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=20454240 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  70: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=8.752) shift_bias=12
;    PoT err: x=31.3% w=31.22% y=2.31%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-94 y_zp=14
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=22813536 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  71: 512→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=4
;    shift_cut=-9 (exacto=8.7763) shift_bias=13
;    PoT err: x=2.36% w=8.6% y=9.26%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-100 y_zp=-5
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=23075680 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  72: 512→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=4
;    shift_cut=-8 (exacto=9.1882) shift_bias=12
;    PoT err: x=30.94% w=34.35% y=22.79%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=12 act=LEAKYRELU x_zp=-93 y_zp=4
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=25434976 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=512 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  73: 1024→1024 kernel=[1, 1] stride=[1, 1]   
;    pos_x=5 pos_w=8 pos_y=4
;    shift_cut=-9 (exacto=8.67) shift_bias=13
;    PoT err: x=29.19% w=19.0% y=27.9%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=13 act=LEAKYRELU x_zp=-99 y_zp=-7
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=25697120 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=1024 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa  74: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=9 pos_y=3
;    shift_cut=-10 (exacto=9.5587) shift_bias=13
;    PoT err: x=25.69% w=26.09% y=26.15%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-10 shift_bias=13 act=LEAKYRELU x_zp=-107 y_zp=8
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=26745696 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  75: 512→1024 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=10 pos_y=5
;    shift_cut=-9 (exacto=9.5131) shift_bias=14
;    PoT err: x=21.69% w=9.69% y=22.99%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=14 act=LEAKYRELU x_zp=-102 y_zp=11
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=27269984 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa  76: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=6 pos_w=9 pos_y=5
;    shift_cut=-10 (exacto=9.3928) shift_bias=15
;    PoT err: x=24.38% w=8.58% y=25.07%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-10 shift_bias=15 act=LEAKYRELU x_zp=-101 y_zp=-43
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=31988576 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  77: 2048→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=6 pos_w=8 pos_y=4
;    shift_cut=-10 (exacto=9.8349) shift_bias=14
;    PoT err: x=10.64% w=16.25% y=16.08%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-10 shift_bias=14 act=LEAKYRELU x_zp=-116 y_zp=58
  LOAD       reg_id=0 channel=2048  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=32512864 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=2048 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  78: 512→1024 kernel=[3, 3] stride=[1, 1]   
;    pos_x=5 pos_w=9 pos_y=4
;    shift_cut=-10 (exacto=9.9437) shift_bias=14
;    PoT err: x=22.57% w=27.62% y=7.74%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=14 act=LEAKYRELU x_zp=-74 y_zp=-10
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=33561440 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa  79: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=5 pos_w=6 pos_y=4
;    shift_cut=-7 (exacto=7.2295) shift_bias=11
;    PoT err: x=20.91% w=32.49% y=10.62%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=11 act=LEAKYRELU x_zp=-108 y_zp=-26
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=38280032 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  80: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.6542) shift_bias=12
;    PoT err: x=39.43% w=21.9% y=38.4%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-112 y_zp=-20
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=38804320 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  81: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.9247) shift_bias=11
;    PoT err: x=35.2% w=9.71% y=21.86%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-98 y_zp=-13
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=38935392 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  82: 256→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=9 pos_y=3
;    shift_cut=-9 (exacto=9.5152) shift_bias=12
;    PoT err: x=31.22% w=14.5% y=5.13%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-109 y_zp=-12
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=39066464 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  83: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=2
;    shift_cut=-9 (exacto=8.6306) shift_bias=11
;    PoT err: x=11.16% w=10.0% y=26.24%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-108 y_zp=-24
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=40246112 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  84: 256→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=9 pos_y=2
;    shift_cut=-10 (exacto=9.261) shift_bias=12
;    PoT err: x=0.22% w=28.64% y=18.84%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=12 act=LEAKYRELU x_zp=-112 y_zp=-24
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=40377184 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  85: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=7.7325) shift_bias=10
;    PoT err: x=6.36% w=28.98% y=27.31%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-112 y_zp=-19
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=41556832 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  86: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=8.2323) shift_bias=10
;    PoT err: x=17.82% w=28.49% y=28.87%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-110 y_zp=-24
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=41687904 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  87: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=2
;    shift_cut=-8 (exacto=7.9185) shift_bias=10
;    PoT err: x=1.73% w=27.0% y=36.7%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-112 y_zp=-1
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=41720672 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  88: 128→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.5347) shift_bias=11
;    PoT err: x=23.57% w=5.94% y=19.77%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-105 y_zp=18
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=41753440 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=128 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  89: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=6 pos_y=2
;    shift_cut=-8 (exacto=8.1022) shift_bias=10
;    PoT err: x=17.35% w=28.51% y=1.05%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-98 y_zp=-29
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=42048352 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  90: 128→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=2
;    shift_cut=-9 (exacto=8.0376) shift_bias=11
;    PoT err: x=23.79% w=16.14% y=24.54%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-113 y_zp=11
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=42081120 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=128 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  91: 256→128 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=5 pos_y=1
;    shift_cut=-7 (exacto=7.2481) shift_bias=8
;    PoT err: x=22.18% w=37.0% y=40.95%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=8 act=LEAKYRELU x_zp=-101 y_zp=25
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=128 ; weights int8 (offset=42376032 bytes)
  LOAD       reg_id=1 channel=128 ; bias int32
  CONV       c_in=256 c_out=128
  SAVE       reg_id=2 channel=128  ; output int8

; ── Capa  92: 128→256 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.2193) shift_bias=11
;    PoT err: x=23.42% w=36.64% y=10.12%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-95 y_zp=0
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=42408800 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=128 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  93: 128→256 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=9 pos_y=2
;    shift_cut=-10 (exacto=9.675) shift_bias=12
;    PoT err: x=23.42% w=31.13% y=25.79%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=12 act=LEAKYRELU x_zp=-95 y_zp=44
  LOAD       reg_id=0 channel=128  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=42703712 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=128 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  94: 256→255 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=6 pos_y=2
;    shift_cut=-8 (exacto=7.2139) shift_bias=10
;    PoT err: x=19.68% w=20.47% y=10.16%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-84 y_zp=81
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=255 ; weights int8 (offset=42998624 bytes)
  LOAD       reg_id=1 channel=255 ; bias int32
  CONV       c_in=256 c_out=255
  SAVE       reg_id=2 channel=255  ; output int8

; ── Capa  95: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=2
;    shift_cut=-9 (exacto=8.6232) shift_bias=11
;    PoT err: x=17.82% w=14.73% y=30.44%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-110 y_zp=-35
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=43063904 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  96: 256→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=9 pos_y=3
;    shift_cut=-9 (exacto=8.4656) shift_bias=12
;    PoT err: x=2.93% w=29.14% y=0.38%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-114 y_zp=-15
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=43194976 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  97: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=2
;    shift_cut=-9 (exacto=8.6713) shift_bias=11
;    PoT err: x=17.0% w=13.0% y=17.78%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=11 act=LEAKYRELU x_zp=-109 y_zp=-34
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=44374624 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa  98: 256→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.384) shift_bias=11
;    PoT err: x=11.76% w=19.46% y=19.23%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-114 y_zp=-19
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=44505696 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa  99: 512→256 kernel=[1, 1] stride=[1, 1]   
;    pos_x=3 pos_w=7 pos_y=3
;    shift_cut=-7 (exacto=8.0243) shift_bias=10
;    PoT err: x=31.65% w=24.03% y=19.72%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-7 shift_bias=10 act=LEAKYRELU x_zp=-110 y_zp=-24
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=256 ; weights int8 (offset=45685344 bytes)
  LOAD       reg_id=1 channel=256 ; bias int32
  CONV       c_in=512 c_out=256
  SAVE       reg_id=2 channel=256  ; output int8

; ── Capa 100: 256→512 kernel=[3, 3] stride=[1, 1]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.7938) shift_bias=11
;    PoT err: x=26.54% w=16.08% y=15.28%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-112 y_zp=44
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=45816416 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa 101: 256→512 kernel=[3, 3] stride=[2, 2]   
;    pos_x=3 pos_w=8 pos_y=3
;    shift_cut=-8 (exacto=8.0368) shift_bias=11
;    PoT err: x=26.54% w=0.78% y=22.38%
  CONVINIT   kernel=3x3 stride=2 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-112 y_zp=-11
  LOAD       reg_id=0 channel=256  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=46996064 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=256 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa 102: 512→255 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=6 pos_y=2
;    shift_cut=-8 (exacto=8.1108) shift_bias=10
;    PoT err: x=7.37% w=38.19% y=37.41%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=10 act=LEAKYRELU x_zp=-85 y_zp=84
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=255 ; weights int8 (offset=48175712 bytes)
  LOAD       reg_id=1 channel=255 ; bias int32
  CONV       c_in=512 c_out=255
  SAVE       reg_id=2 channel=255  ; output int8

; ── Capa 103: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.8138) shift_bias=12
;    PoT err: x=4.44% w=7.66% y=27.94%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-108 y_zp=-27
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=48306272 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa 104: 512→1024 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=9 pos_y=3
;    shift_cut=-10 (exacto=9.343) shift_bias=13
;    PoT err: x=0.36% w=22.13% y=22.34%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-10 shift_bias=13 act=LEAKYRELU x_zp=-112 y_zp=-13
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=48830560 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa 105: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=7.7595) shift_bias=11
;    PoT err: x=3.25% w=10.67% y=8.96%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-109 y_zp=-25
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=53549152 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa 106: 512→1024 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=9.1999) shift_bias=12
;    PoT err: x=14.46% w=35.36% y=0.81%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-112 y_zp=-39
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=54073440 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa 107: 1024→512 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.054) shift_bias=12
;    PoT err: x=26.35% w=28.33% y=1.69%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-115 y_zp=-11
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=512 ; weights int8 (offset=58792032 bytes)
  LOAD       reg_id=1 channel=512 ; bias int32
  CONV       c_in=1024 c_out=512
  SAVE       reg_id=2 channel=512  ; output int8

; ── Capa 108: 512→1024 kernel=[3, 3] stride=[1, 1]   
;    pos_x=4 pos_w=8 pos_y=3
;    shift_cut=-9 (exacto=8.8683) shift_bias=12
;    PoT err: x=13.38% w=24.79% y=18.42%
  CONVINIT   kernel=3x3 stride=1 shift_cut=-9 shift_bias=12 act=LEAKYRELU x_zp=-108 y_zp=-2
  LOAD       reg_id=0 channel=512  ; input int8
  LOAD       reg_id=1 channel=1024 ; weights int8 (offset=59316320 bytes)
  LOAD       reg_id=1 channel=1024 ; bias int32
  CONV       c_in=512 c_out=1024
  SAVE       reg_id=2 channel=1024  ; output int8

; ── Capa 109: 1024→255 kernel=[1, 1] stride=[1, 1]   
;    pos_x=4 pos_w=7 pos_y=3
;    shift_cut=-8 (exacto=8.2443) shift_bias=11
;    PoT err: x=6.67% w=20.02% y=27.97%
  CONVINIT   kernel=1x1 stride=1 shift_cut=-8 shift_bias=11 act=LEAKYRELU x_zp=-105 y_zp=67
  LOAD       reg_id=0 channel=1024  ; input int8
  LOAD       reg_id=1 channel=255 ; weights int8 (offset=64034912 bytes)
  LOAD       reg_id=1 channel=255 ; bias int32
  CONV       c_in=1024 c_out=255
  SAVE       reg_id=2 channel=255  ; output int8

  END