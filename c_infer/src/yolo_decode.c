#include "yolo_decode.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

/* ── anchors YOLOv4-416 (del archivo yolov4-leaky-416_anchors.txt) ─────────
   Ordenados igual que los tensores de salida:
     escala 52x52 -> anchors 0,1,2  (objetos pequeños)
     escala 26x26 -> anchors 3,4,5  (objetos medianos)
     escala 13x13 -> anchors 6,7,8  (objetos grandes)
*/
static const float ANCHORS[9][2] = {
    { 10, 13}, { 16,  30}, { 33,  23},   /* escala 52x52 */
    { 30, 61}, { 62,  45}, { 59, 119},   /* escala 26x26 */
    {116, 90}, {156, 198}, {373, 326},   /* escala 13x13 */
};

/* sigmoid en float — solo para postproceso, no en el camino caliente INT8 */
static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ── candidato interno antes de NMS ─────────────────────────────────────── */
typedef struct {
    float x1, y1, x2, y2, conf;
    int   class_id;
} Candidate;

#define MAX_CAND 4000

static Candidate g_cands[MAX_CAND];
static int       g_ncands;

/* ── decodifica un tensor de una escala ──────────────────────────────────── */
static void decode_scale(
    const float *feat,      /* tensor (1, gH, gW, 255) */
    int gH, int gW,         /* grid size */
    int anchor_base,        /* indice base en ANCHORS[] */
    float conf_thresh
) {
    /*
     * feat layout: [batch=1][row][col][anchor * (5 + 80)]
     * Stride de un elemento: gW * YOLO_NUM_ANCHOR * (5 + YOLO_NUM_CLASS)
     *
     * Para cada celda (gy, gx) y cada anchor a:
     *   offset = (gy*gW + gx) * YOLO_NUM_ANCHOR*(5+80) + a*(5+80)
     *   tx = feat[offset+0]
     *   ty = feat[offset+1]
     *   tw = feat[offset+2]
     *   th = feat[offset+3]
     *   tc = feat[offset+4]   (objectness)
     *   tp[0..79] = feat[offset+5 .. offset+84]
     */
    const int stride = YOLO_NUM_ANCHOR * (5 + YOLO_NUM_CLASS);

    for (int gy = 0; gy < gH; gy++) {
        for (int gx = 0; gx < gW; gx++) {
            const float *cell = feat + (gy * gW + gx) * stride;

            for (int a = 0; a < YOLO_NUM_ANCHOR; a++) {
                const float *box = cell + a * (5 + YOLO_NUM_CLASS);

                float obj = sigmoid(box[4]);
                if (obj < conf_thresh) continue;

                /* clase con mayor probabilidad */
                int   best_cls  = 0;
                float best_prob = 0.0f;
                for (int c = 0; c < YOLO_NUM_CLASS; c++) {
                    float p = sigmoid(box[5 + c]);
                    if (p > best_prob) { best_prob = p; best_cls = c; }
                }

                float conf = obj * best_prob;
                if (conf < conf_thresh) continue;

                /* coordenadas en espacio normalizado 0..1 */
                float bx = (sigmoid(box[0]) + gx) / gW;
                float by = (sigmoid(box[1]) + gy) / gH;
                float bw = ANCHORS[anchor_base + a][0] * expf(box[2]) / YOLO_INPUT_W;
                float bh = ANCHORS[anchor_base + a][1] * expf(box[3]) / YOLO_INPUT_H;

                if (g_ncands >= MAX_CAND) return;
                Candidate *c_ptr = &g_cands[g_ncands++];
                c_ptr->x1       = bx - bw * 0.5f;
                c_ptr->y1       = by - bh * 0.5f;
                c_ptr->x2       = bx + bw * 0.5f;
                c_ptr->y2       = by + bh * 0.5f;
                c_ptr->conf     = conf;
                c_ptr->class_id = best_cls;
            }
        }
    }
}

/* ── IoU entre dos cajas ─────────────────────────────────────────────────── */
static float iou(const Candidate *a, const Candidate *b) {
    float ix1 = a->x1 > b->x1 ? a->x1 : b->x1;
    float iy1 = a->y1 > b->y1 ? a->y1 : b->y1;
    float ix2 = a->x2 < b->x2 ? a->x2 : b->x2;
    float iy2 = a->y2 < b->y2 ? a->y2 : b->y2;

    float iw = ix2 - ix1; if (iw <= 0) return 0.0f;
    float ih = iy2 - iy1; if (ih <= 0) return 0.0f;

    float inter = iw * ih;
    float area_a = (a->x2-a->x1) * (a->y2-a->y1);
    float area_b = (b->x2-b->x1) * (b->y2-b->y1);
    return inter / (area_a + area_b - inter);
}

/* ── comparador para qsort (descendente por confianza) ───────────────────── */
static int cmp_conf(const void *a, const void *b) {
    const Candidate *ca = (const Candidate *)a;
    const Candidate *cb = (const Candidate *)b;
    if (cb->conf > ca->conf) return  1;
    if (cb->conf < ca->conf) return -1;
    return 0;
}

/* ── NMS greedy por clase ────────────────────────────────────────────────── */
static int nms(float iou_thresh, Detection *dets) {
    /* ordenar por confianza descendente */
    qsort(g_cands, g_ncands, sizeof(Candidate), cmp_conf);

    static int suppressed[MAX_CAND];
    memset(suppressed, 0, g_ncands * sizeof(int));

    int ndet = 0;
    for (int i = 0; i < g_ncands && ndet < YOLO_MAX_DET; i++) {
        if (suppressed[i]) continue;
        Detection *d = &dets[ndet++];
        d->x1       = g_cands[i].x1;
        d->y1       = g_cands[i].y1;
        d->x2       = g_cands[i].x2;
        d->y2       = g_cands[i].y2;
        d->conf     = g_cands[i].conf;
        d->class_id = g_cands[i].class_id;

        for (int j = i + 1; j < g_ncands; j++) {
            if (suppressed[j]) continue;
            if (g_cands[j].class_id != g_cands[i].class_id) continue;
            if (iou(&g_cands[i], &g_cands[j]) > iou_thresh)
                suppressed[j] = 1;
        }
    }
    return ndet;
}

/* ── funcion publica ────────────────────────────────────────────────────── */
int yolo_decode(
    const float *feat_s0,
    const float *feat_s1,
    const float *feat_s2,
    float conf_thresh,
    float iou_thresh,
    Detection *dets
) {
    g_ncands = 0;
    decode_scale(feat_s0, 52, 52, 0, conf_thresh);  /* anchors 0-2 */
    decode_scale(feat_s1, 26, 26, 3, conf_thresh);  /* anchors 3-5 */
    decode_scale(feat_s2, 13, 13, 6, conf_thresh);  /* anchors 6-8 */
    return nms(iou_thresh, dets);
}
