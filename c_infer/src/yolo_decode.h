#ifndef YOLO_DECODE_H
#define YOLO_DECODE_H

#include <stdint.h>

#define YOLO_INPUT_W   416
#define YOLO_INPUT_H   416
#define YOLO_NUM_CLASS  80
#define YOLO_NUM_ANCHOR  3
#define YOLO_MAX_DET   200

/* Una deteccion final */
typedef struct {
    float x1, y1, x2, y2;   /* coordenadas normalizadas 0..1 */
    float conf;
    int   class_id;
} Detection;

/*
 * Decodifica los 3 tensores de salida de YOLOv4-416 y aplica NMS.
 *
 * feat_sX : puntero al tensor de escala X (float32 ya dequantizado por ORT)
 *   feat_s0 -> (1, 52, 52, 255)  anchors pequeños
 *   feat_s1 -> (1, 26, 26, 255)  anchors medianos
 *   feat_s2 -> (1, 13, 13, 255)  anchors grandes
 *
 * conf_thresh : umbral de confianza (p.ej. 0.30f)
 * iou_thresh  : umbral IoU para NMS  (p.ej. 0.45f)
 * dets        : array de salida, tamaño >= YOLO_MAX_DET
 * returns     : numero de detecciones escritas en dets
 */
int yolo_decode(
    const float *feat_s0,   /* 52x52 */
    const float *feat_s1,   /* 26x26 */
    const float *feat_s2,   /* 13x13 */
    float conf_thresh,
    float iou_thresh,
    Detection *dets
);

#endif /* YOLO_DECODE_H */
