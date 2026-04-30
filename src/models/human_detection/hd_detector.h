#ifndef CENSORCORE_HD_DETECTOR_H
#define CENSORCORE_HD_DETECTOR_H

#include <vector>

#include "../../detection/detection_types.h"

/**
 * @brief Runs inference using the HD (human-detection / body-seg) ONNX model.
 *
 * The session is initialized once on the first call (static local) using the
 * model path from AppConfig::instance().flags().body_detection_model.
 * CUDA is attempted first; on failure the session falls back to CPU.
 *
 * Thread-safety: Ort::Session::Run() is thread-safe; the static session is
 * safe to call from a single dedicated worker thread (hd_worker).
 *
 * @param inputData   Flattened CHW float32 tensor (RGB, [0,1]), prepared by
 *                    prepareImageForYolo().
 * @param inputShape  Tensor shape, e.g. {1, 3, 640, 640}.
 * @return DetectorOutput  Raw output tensors + shapes. Postprocessing is the
 *                         caller's responsibility.
 */
DetectorOutput runDetectorHD(
    std::vector<float>&         inputData,
    const std::vector<int64_t>& inputShape);


#endif //CENSORCORE_HD_DETECTOR_H