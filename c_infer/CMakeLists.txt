cmake_minimum_required(VERSION 3.16)
project(yolov4_infer C)

set(CMAKE_C_STANDARD 99)

# ── detectar plataforma target ─────────────────────────────────────────────
if(NOT TARGET_ARCH)
    set(TARGET_ARCH "x86")   # default: compilar para maquina local
endif()

message(STATUS "TARGET_ARCH = ${TARGET_ARCH}")

# ── ONNX Runtime: seleccionar la version correcta segun plataforma ─────────
if(TARGET_ARCH STREQUAL "arm")
    # Cross-compilacion para ARM Cortex-A9 (ZedBoard Linux 32-bit)
    # Requiere: arm-linux-gnueabihf-gcc instalado y el paquete ORT ARM
    set(ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-linux-arm-1.20.1")
    set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc)
    set(CMAKE_SYSTEM_NAME Linux)
    set(CMAKE_SYSTEM_PROCESSOR armv7)
else()
    # Windows x64 con MinGW o MSVC
    set(ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-win-x64-1.20.1")
endif()

# ── includes y librerias ORT ───────────────────────────────────────────────
include_directories(
    ${ORT_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(TARGET_ARCH STREQUAL "arm")
    set(ORT_LIB "${ORT_DIR}/lib/libonnxruntime.so")
else()
    # import lib generada con dlltool para MinGW-w64 (64-bit)
    set(ORT_LIB "${ORT_DIR}/lib/libonnxruntime.a")
endif()

# ── ejecutable ────────────────────────────────────────────────────────────
add_executable(yolov4_infer
    src/main.c
    src/yolo_decode.c
    src/image_utils.c
)

target_link_libraries(yolov4_infer ${ORT_LIB} m)

# ── post-build: copiar DLL al directorio de salida (solo Windows) ─────────
if(NOT TARGET_ARCH STREQUAL "arm")
    add_custom_command(TARGET yolov4_infer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_DIR}/lib/onnxruntime.dll"
            $<TARGET_FILE_DIR:yolov4_infer>
        COMMENT "Copiando onnxruntime.dll..."
    )
endif()

message(STATUS "ORT_DIR = ${ORT_DIR}")
message(STATUS "ORT_LIB = ${ORT_LIB}")
