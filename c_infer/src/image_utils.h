#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include <stdint.h>

/*
 * Carga una imagen (JPG/PNG/BMP) desde disco,
 * la redimensiona con letterbox a 416x416 preservando aspect ratio
 * (padding gris 128) y devuelve los pixeles como float32 [0..1]
 * con formato NHWC: shape (1, 416, 416, 3) RGB.
 *
 * out_buf : buffer pre-asignado de tamaño 1*416*416*3 floats
 * orig_w, orig_h : dimensiones originales de la imagen
 * pad_x, pad_y   : padding en pixeles aplicado (para deshacer en postproceso)
 * scale          : factor de escala aplicado
 *
 * Devuelve 0 en exito, -1 en error.
 */
int load_image_letterbox(
    const char *path,
    float      *out_buf,
    int        *orig_w,
    int        *orig_h,
    int        *pad_x,
    int        *pad_y,
    float      *scale
);

#endif /* IMAGE_UTILS_H */
