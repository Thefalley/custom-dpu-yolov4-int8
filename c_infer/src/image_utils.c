/*
 * image_utils.c
 * Carga y preprocesa imagenes para YOLOv4-416.
 * Usa stb_image (header-only, ya incluido en el proyecto).
 */

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "image_utils.h"
#include "yolo_decode.h"   /* para YOLO_INPUT_W / H */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* resize bilineal minimo (no depende de opencv) */
static void bilinear_resize(
    const uint8_t *src, int sw, int sh,
    uint8_t       *dst, int dw, int dh
) {
    for (int y = 0; y < dh; y++) {
        float fy  = (y + 0.5f) * sh / dh - 0.5f;
        int   y0  = (int)fy;  if (y0 < 0) y0 = 0;
        int   y1  = y0 + 1;   if (y1 >= sh) y1 = sh - 1;
        float dy  = fy - y0;

        for (int x = 0; x < dw; x++) {
            float fx  = (x + 0.5f) * sw / dw - 0.5f;
            int   x0  = (int)fx;  if (x0 < 0) x0 = 0;
            int   x1  = x0 + 1;   if (x1 >= sw) x1 = sw - 1;
            float dx  = fx - x0;

            for (int c = 0; c < 3; c++) {
                float v00 = src[(y0*sw + x0)*3 + c];
                float v01 = src[(y0*sw + x1)*3 + c];
                float v10 = src[(y1*sw + x0)*3 + c];
                float v11 = src[(y1*sw + x1)*3 + c];
                float val = v00*(1-dx)*(1-dy) + v01*dx*(1-dy)
                          + v10*(1-dx)*dy     + v11*dx*dy;
                dst[(y*dw + x)*3 + c] = (uint8_t)(val + 0.5f);
            }
        }
    }
}

int load_image_letterbox(
    const char *path,
    float      *out_buf,
    int        *orig_w,
    int        *orig_h,
    int        *pad_x,
    int        *pad_y,
    float      *scale_out
) {
    int w, h, ch;
    uint8_t *img = stbi_load(path, &w, &h, &ch, 3);  /* fuerza RGB */
    if (!img) {
        fprintf(stderr, "Error cargando imagen: %s\n", path);
        return -1;
    }
    *orig_w = w;
    *orig_h = h;

    /* calcular escala letterbox */
    float sx = (float)YOLO_INPUT_W / w;
    float sy = (float)YOLO_INPUT_H / h;
    float sc = sx < sy ? sx : sy;
    *scale_out = sc;

    int new_w = (int)(w * sc);
    int new_h = (int)(h * sc);
    *pad_x = (YOLO_INPUT_W - new_w) / 2;
    *pad_y = (YOLO_INPUT_H - new_h) / 2;

    /* buffer para imagen redimensionada */
    uint8_t *resized = (uint8_t *)malloc(new_w * new_h * 3);
    bilinear_resize(img, w, h, resized, new_w, new_h);
    stbi_image_free(img);

    /* llenar output con gris 128/255 = 0.502 */
    int total = YOLO_INPUT_W * YOLO_INPUT_H * 3;
    for (int i = 0; i < total; i++)
        out_buf[i] = 128.0f / 255.0f;

    /* copiar imagen redimensionada en la zona central */
    for (int y = 0; y < new_h; y++) {
        for (int x = 0; x < new_w; x++) {
            int dst_idx = ((*pad_y + y) * YOLO_INPUT_W + (*pad_x + x)) * 3;
            int src_idx = (y * new_w + x) * 3;
            out_buf[dst_idx + 0] = resized[src_idx + 0] / 255.0f;  /* R */
            out_buf[dst_idx + 1] = resized[src_idx + 1] / 255.0f;  /* G */
            out_buf[dst_idx + 2] = resized[src_idx + 2] / 255.0f;  /* B */
        }
    }

    free(resized);
    return 0;
}
