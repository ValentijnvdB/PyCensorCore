cmake_minimum_required(VERSION 3.21...4.1)

# ============================ Project ============================
project(CensorCore LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_CUDA "Build with CUDA/TensorRT ONNX Runtime providers" ON)

# ============================ Python ============================
find_package(Python COMPONENTS Interpreter Development REQUIRED)

execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
        "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")

# ============================ ONNX Runtime ============================
# Resolve version from whichever ORT package is installed (gpu or cpu)
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
        "import onnxruntime; print(onnxruntime.__version__)"
        OUTPUT_VARIABLE ORT_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
)

# Select the right tarball for this platform
if(WIN32)
    if(ENABLE_CUDA)
        set(ORT_TARBALL_NAME "onnxruntime-win-x64-gpu-${ORT_VERSION}.zip")
        set(ORT_TARBALL_EXTRACTED "onnxruntime-win-x64-gpu-${ORT_VERSION}")
    else()
        set(ORT_TARBALL_NAME "onnxruntime-win-x64-${ORT_VERSION}.zip")
        set(ORT_TARBALL_EXTRACTED "onnxruntime-win-x64-${ORT_VERSION}")
    endif()

elseif(UNIX)
    if(ENABLE_CUDA)
        set(ORT_TARBALL_NAME "onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz")
        set(ORT_TARBALL_EXTRACTED "onnxruntime-linux-x64-gpu-${ORT_VERSION}")
    else()
        set(ORT_TARBALL_NAME "onnxruntime-linux-x64-${ORT_VERSION}.tgz")
        set(ORT_TARBALL_EXTRACTED "onnxruntime-linux-x64-${ORT_VERSION}")
    endif()
else()
    message(FATAL_ERROR "Unsupported platform")
endif()

set(ORT_TARBALL_URL
        "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_TARBALL_NAME}"
)
set(ORT_DOWNLOAD_DIR "${CMAKE_BINARY_DIR}/onnxruntime-${ORT_VERSION}")

if(NOT EXISTS "${ORT_DOWNLOAD_DIR}")
    message(STATUS "Downloading ONNX Runtime ${ORT_VERSION} headers...")
    file(DOWNLOAD
            "${ORT_TARBALL_URL}"
            "${CMAKE_BINARY_DIR}/onnxruntime-dl${CMAKE_DOWNLOAD_TIMESTAMP}"
            SHOW_PROGRESS
            STATUS DOWNLOAD_STATUS
    )
    list(GET DOWNLOAD_STATUS 0 DOWNLOAD_STATUS_CODE)
    if(NOT DOWNLOAD_STATUS_CODE EQUAL 0)
        message(FATAL_ERROR "Failed to download ONNX Runtime: ${DOWNLOAD_STATUS}")
    endif()
    file(ARCHIVE_EXTRACT
            INPUT "${CMAKE_BINARY_DIR}/onnxruntime-dl${CMAKE_DOWNLOAD_TIMESTAMP}"
            DESTINATION "${CMAKE_BINARY_DIR}"
    )
    file(RENAME
            "${CMAKE_BINARY_DIR}/${ORT_TARBALL_EXTRACTED}"
            "${ORT_DOWNLOAD_DIR}"
    )
endif()

set(ORT_INCLUDE_DIR "${ORT_DOWNLOAD_DIR}/include")

# Locate the ORT library from the pip package (stays in sync with runtime)
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
        "import onnxruntime; print(onnxruntime.__file__)"
        OUTPUT_VARIABLE ORT_INIT_FILE
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
)
cmake_path(GET ORT_INIT_FILE PARENT_PATH ORT_PACKAGE_DIR)
set(ORT_LIB_DIR "${ORT_PACKAGE_DIR}/capi")

if(WIN32)
    # Link against the import lib; the .dll is bundled separately
    file(GLOB ORT_SHARED_LIB "${ORT_LIB_DIR}/onnxruntime*.lib")
    list(FILTER ORT_SHARED_LIB EXCLUDE REGEX "providers")
    list(GET ORT_SHARED_LIB 0 ORT_SHARED_LIB)

    file(GLOB ORT_RUNTIME_DLLS "${ORT_LIB_DIR}/onnxruntime*.dll")
    list(FILTER ORT_RUNTIME_DLLS EXCLUDE REGEX "providers")

    if(ENABLE_CUDA)
        file(GLOB ORT_PROVIDER_LIBS
                "${ORT_LIB_DIR}/onnxruntime_providers_shared.dll"
                "${ORT_LIB_DIR}/onnxruntime_providers_cuda.dll"
                "${ORT_LIB_DIR}/onnxruntime_providers_tensorrt.dll"
        )
    else()
        set(ORT_PROVIDER_LIBS "")
    endif()
else()
    # Linux: link .so, create versioned symlink for RPATH resolution
    file(GLOB ORT_SHARED_LIB "${ORT_LIB_DIR}/libonnxruntime.so*")
    list(FILTER ORT_SHARED_LIB EXCLUDE REGEX "providers")
    list(GET ORT_SHARED_LIB 0 ORT_SHARED_LIB)

    if(ENABLE_CUDA)
        file(GLOB ORT_PROVIDER_LIBS
                "${ORT_LIB_DIR}/libonnxruntime_providers_shared.so"
                "${ORT_LIB_DIR}/libonnxruntime_providers_cuda.so"
                "${ORT_LIB_DIR}/libonnxruntime_providers_tensorrt.so"
        )
    else()
        set(ORT_PROVIDER_LIBS "")
    endif()
endif()

message(STATUS "ENABLE_CUDA:     ${ENABLE_CUDA}")
message(STATUS "ORT version:     ${ORT_VERSION}")
message(STATUS "ORT include dir: ${ORT_INCLUDE_DIR}")
message(STATUS "ORT lib:         ${ORT_SHARED_LIB}")
message(STATUS "ORT providers:   ${ORT_PROVIDER_LIBS}")

# ============================ Other packages ============================
find_package(OpenCV REQUIRED)
find_package(Clipper2 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json 3 REQUIRED)
find_package(pybind11 REQUIRED)

# ============================ Censor Core Library ============================
add_library(lib_censor_core SHARED
        src/censor.cpp
        src/censor.h

        # box
        src/box/box.h
        src/box/box.cpp
        src/box/box_utils.cpp
        src/box/box_utils.h

        # config
        src/config/censor_config.h
        src/config/censor_config.cpp
        src/config/config_utils.h
        src/config/config_utils.cpp
        src/config/pipeline_config.h
        src/config/pipeline_config.cpp

        # types
        src/types/blocking_queue.h

        # draw
        src/draw/draw.cpp
        src/draw/draw.h
        src/draw/overlay.cpp
        src/draw/overlay.h
        src/draw/inverse.cpp
        src/draw/border.cpp
        src/draw/border.h
        src/draw/ai_remove.cpp
        src/draw/ai_remove.h
        src/draw/watermark.cpp
        src/draw/watermark.h
        src/draw/custom_style.cpp
        src/draw/custom_style.h

        # detection
        src/detection/model_graph.h
        src/detection/model_graph.cpp
        src/detection/process.cpp
        src/detection/process.h

        # pipeline
        src/pipeline/image_pipeline.cpp
        src/pipeline/image_pipeline.h

        # geometry
        src/geometry/polygon.h
        src/geometry/polygon.cpp

        # inference
        src/inference/onnx_session.h
        src/inference/onnx_session.cpp
        src/inference/inference_worker.h
        src/inference/inference_worker.cpp

        # models
        src/models/yolo/yolo_model.h
        src/models/yolo/yolo_model.cpp
        src/models/yolo/yolo_runner.h
        src/models/yolo/yolo_runner.cpp

        src/models/eye_detection/eye_detection.cpp
        src/models/eye_detection/eye_detection.h
        src/models/eye_detection/ed_postprocess.cpp
        src/models/eye_detection/ed_postprocess.h

        # video
        src/video/video_job.h
        src/video/video_pipeline.h
        src/video/video_pipeline.cpp

        # cache
        src/cache_utils.cpp
        src/cache_utils.h
)

target_include_directories(lib_censor_core PRIVATE
        ${ORT_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/censor_core/include   # censor_style_plugin.h (also shipped in the wheel)
)

target_link_libraries(lib_censor_core
        PUBLIC
        opencv_core
        opencv_imgproc
        opencv_imgcodecs
        opencv_videoio
        opencv_dnn
        nlohmann_json::nlohmann_json
        PRIVATE
        ${ORT_SHARED_LIB}
        yaml-cpp::yaml-cpp
        Clipper2::Clipper2
        ${CMAKE_DL_LIBS}                                   # dlopen for custom style plugins
)

if(ENABLE_CUDA)
    target_compile_definitions(lib_censor_core PRIVATE CENSOR_CORE_CUDA=1)
endif()

# Platform-specific output settings
if(UNIX)
    set_target_properties(lib_censor_core PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH TRUE
    )

    # Create libonnxruntime.so.1 symlink at build time (not configure time)
    set(ORT_SYMLINK "${CMAKE_BINARY_DIR}/libonnxruntime.so.1")
    add_custom_command(TARGET lib_censor_core POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E create_symlink
            "${ORT_SHARED_LIB}"
            "${ORT_SYMLINK}"
            COMMENT "Creating libonnxruntime.so.1 symlink"
    )
endif()

if(WIN32)
    set_target_properties(lib_censor_core PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
endif()

# ============================ Python module ============================
python_add_library(censor_core MODULE src/censor_core.cpp WITH_SOABI)
target_link_libraries(censor_core PRIVATE pybind11::headers lib_censor_core)

if(UNIX)
    set_target_properties(censor_core PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH TRUE
    )
endif()

# ============================ Install ============================
install(TARGETS lib_censor_core DESTINATION censor_core)
install(TARGETS censor_core DESTINATION censor_core)
install(FILES
        censor_core/py.typed
        censor_core/censor_core.pyi
        DESTINATION censor_core
)

# Install ORT runtime libs
if(UNIX)
    install(FILES "${ORT_SYMLINK}" DESTINATION censor_core)
    install(FILES ${ORT_PROVIDER_LIBS} DESTINATION censor_core)
endif()

if(WIN32)
    install(FILES ${ORT_RUNTIME_DLLS} DESTINATION censor_core)
    install(FILES ${ORT_PROVIDER_LIBS} DESTINATION censor_core)
endif()