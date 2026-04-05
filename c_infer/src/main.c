/*
 * main.c — Inferencia YOLOv4-416 INT8 con ONNX Runtime C API
 *
 * Compila para Windows x86 y ARM Linux (mismo codigo fuente).
 * El modelo ONNX usa QDQ INT8: internamente las convoluciones se ejecutan
 * como  int8_t x int8_t -> int32_t  en ONNX Runtime (sin float en el
 * camino caliente).
 *
 * Uso:
 *   yolov4_infer <imagen.jpg> [modelo.onnx]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sal_stub.h"
#include "onnxruntime_c_api.h"
#include "yolo_decode.h"
#include "image_utils.h"

/* nombres de los 80 clases COCO (mismo orden que coco_classes.txt) */
static const char *COCO_CLASSES[80] = {
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
    "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
    "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush"
};

/* macro de comprobacion de errores ORT */
#define ORT_CHECK(expr) do { \
    OrtStatus *_s = (expr); \
    if (_s) { \
        const char *msg = g_ort->GetErrorMessage(_s); \
        fprintf(stderr, "ORT error [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_ort->ReleaseStatus(_s); \
        exit(1); \
    } \
} while(0)

static const OrtApi *g_ort = NULL;

/* ── utilidad: tiempo en ms ────────────────────────────────────────────── */
#ifdef _WIN32
#  include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#  include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#endif

/* ── main ──────────────────────────────────────────────────────────────── */
int main(int argc, char **argv) {
    const char *image_path = (argc > 1) ? argv[1] : "../../results/images_src/test_image.jpg";
    const char *model_path = (argc > 2) ? argv[2] : "../../models/custom/yolov4_int8_qop.onnx";

    printf("Modelo : %s\n", model_path);
    printf("Imagen : %s\n\n", image_path);

    /* ── 1. Inicializar ONNX Runtime ─────────────────────────────────── */
    g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!g_ort) { fprintf(stderr, "Error: no se pudo obtener ORT API\n"); return 1; }

    OrtEnv *env = NULL;
    ORT_CHECK(g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "yolov4", &env));

    OrtSessionOptions *opts = NULL;
    ORT_CHECK(g_ort->CreateSessionOptions(&opts));
    ORT_CHECK(g_ort->SetIntraOpNumThreads(opts, 1));  /* 1 hilo: Cortex-A9 */
    ORT_CHECK(g_ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

    /* ── 2. Cargar modelo ────────────────────────────────────────────── */
    OrtSession *session = NULL;
#ifdef _WIN32
    /* En Windows OrtCreateSession necesita wchar_t */
    wchar_t wpath[512];
    mbstowcs(wpath, model_path, 512);
    ORT_CHECK(g_ort->CreateSession(env, wpath, opts, &session));
#else
    ORT_CHECK(g_ort->CreateSession(env, model_path, opts, &session));
#endif

    /* ── 3. Inspeccionar inputs/outputs ──────────────────────────────── */
    OrtAllocator *alloc = NULL;
    ORT_CHECK(g_ort->GetAllocatorWithDefaultOptions(&alloc));

    size_t n_in = 0, n_out = 0;
    ORT_CHECK(g_ort->SessionGetInputCount(session, &n_in));
    ORT_CHECK(g_ort->SessionGetOutputCount(session, &n_out));

    printf("Inputs : %zu\n", n_in);
    for (size_t i = 0; i < n_in; i++) {
        char *name = NULL;
        ORT_CHECK(g_ort->SessionGetInputName(session, i, alloc, &name));
        printf("  [%zu] %s\n", i, name);
        alloc->Free(alloc, name);
    }
    printf("Outputs: %zu\n", n_out);
    char *out_names[3] = {NULL, NULL, NULL};
    for (size_t i = 0; i < n_out && i < 3; i++) {
        ORT_CHECK(g_ort->SessionGetOutputName(session, i, alloc, &out_names[i]));
        printf("  [%zu] %s\n", i, out_names[i]);
    }
    printf("\n");

    /* ── 4. Preprocesar imagen (float32 [0..1], NHWC 1x416x416x3) ─────
       El modelo ONNX tiene input float32 en su interfaz externa.
       Internamente, el primer QDQ node cuantiza a int8 antes de la
       primera convolucion. Todo el compute interno es INT8/INT32.
    ────────────────────────────────────────────────────────────────────*/
    static float input_buf[1 * YOLO_INPUT_H * YOLO_INPUT_W * 3];
    int orig_w, orig_h, pad_x, pad_y;
    float sc;
    if (load_image_letterbox(image_path, input_buf, &orig_w, &orig_h,
                             &pad_x, &pad_y, &sc) != 0) {
        return 1;
    }
    printf("Imagen original: %dx%d  ->  416x416 (scale=%.3f, pad=%d,%d)\n\n",
           orig_w, orig_h, sc, pad_x, pad_y);

    /* ── 5. Crear tensor de entrada ORT ──────────────────────────────── */
    OrtMemoryInfo *mem_info = NULL;
    ORT_CHECK(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));

    int64_t in_shape[] = {1, YOLO_INPUT_H, YOLO_INPUT_W, 3};
    OrtValue *in_tensor = NULL;
    ORT_CHECK(g_ort->CreateTensorWithDataAsOrtValue(
        mem_info,
        input_buf,
        sizeof(input_buf),
        in_shape, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor
    ));
    g_ort->ReleaseMemoryInfo(mem_info);

    /* ── 6. Inferencia ───────────────────────────────────────────────── */
    const char *in_names[] = {"image_input:0"};
    OrtValue   *out_tensors[3] = {NULL, NULL, NULL};

    printf("Ejecutando inferencia INT8...\n");
    double t0 = now_ms();
    ORT_CHECK(g_ort->Run(
        session,
        NULL,
        in_names,  (const OrtValue *const *)&in_tensor, 1,
        (const char *const *)out_names, n_out,
        out_tensors
    ));
    double t1 = now_ms();
    printf("  Tiempo: %.0f ms\n\n", t1 - t0);

    /* ── 7. Extraer punteros a los 3 tensores de salida ─────────────── */
    float *feat[3] = {NULL, NULL, NULL};
    for (size_t i = 0; i < n_out && i < 3; i++) {
        ORT_CHECK(g_ort->GetTensorMutableData(out_tensors[i], (void **)&feat[i]));
    }

    /*
     * Los tensores de salida son float32 (dequantizados por ORT al final).
     * El computo interno fue INT8. Shapes esperados:
     *   feat[0] -> (1, 52, 52, 255)   anchors pequeños
     *   feat[1] -> (1, 26, 26, 255)   anchors medianos
     *   feat[2] -> (1, 13, 13, 255)   anchors grandes
     */

    /* ── 8. Decodificar + NMS ────────────────────────────────────────── */
    static Detection dets[YOLO_MAX_DET];
    int ndet = yolo_decode(
        feat[0], feat[1], feat[2],
        0.30f,   /* conf threshold */
        0.45f,   /* iou  threshold */
        dets
    );

    /* ── 9. Imprimir resultados ──────────────────────────────────────── */
    printf("Detecciones (conf > 0.30): %d\n", ndet);
    printf("%-20s  conf   x1     y1     x2     y2\n", "clase");
    printf("%-20s  ----   ----   ----   ----   ----\n", "----");
    for (int i = 0; i < ndet; i++) {
        Detection *d = &dets[i];
        /* deshacer padding para coordenadas en imagen original */
        float x1 = (d->x1 * YOLO_INPUT_W - pad_x) / (orig_w * sc) * orig_w;
        float y1 = (d->y1 * YOLO_INPUT_H - pad_y) / (orig_h * sc) * orig_h;
        float x2 = (d->x2 * YOLO_INPUT_W - pad_x) / (orig_w * sc) * orig_w;
        float y2 = (d->y2 * YOLO_INPUT_H - pad_y) / (orig_h * sc) * orig_h;
        printf("%-20s  %.3f  %5.0f  %5.0f  %5.0f  %5.0f\n",
               COCO_CLASSES[d->class_id], d->conf, x1, y1, x2, y2);
    }

    /* ── 10. Liberar recursos ────────────────────────────────────────── */
    for (int i = 0; i < 3; i++) {
        if (out_tensors[i]) g_ort->ReleaseValue(out_tensors[i]);
        if (out_names[i])   alloc->Free(alloc, out_names[i]);
    }
    g_ort->ReleaseValue(in_tensor);
    g_ort->ReleaseSession(session);
    g_ort->ReleaseSessionOptions(opts);
    g_ort->ReleaseEnv(env);

    return 0;
}
