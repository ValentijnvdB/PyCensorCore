#ifndef CENSORCORE_V3_H
#define CENSORCORE_V3_H

#include <vector>

#include <opencv2/core.hpp>

#include "../../detection/detection_types.h"

// ---------------------------------------------------------------------------
// NudeNetV3 (YOLOv8 detection exported to ONNX)
//
// prepareImage : BGR -> RGB, resize keeping aspect ratio + 32-align,
//                normalize to [0,1], NCHW {1, 3, H, W}.
// postprocess  : decode [1, 4 + C, N], NMS, map boxes back to image space.
// Inference itself runs on the pipeline's InferenceWorker.
// ---------------------------------------------------------------------------

namespace nudenet_v3 {

void prepareImage(
    const cv::Mat&          image,
    int                     targetSize,
    std::vector<float>&     outData,
    std::vector<int64_t>&   outShape);

std::vector<Detection> postprocess(
    const DetectorOutput&       output,
    const cv::Size&             originalSize,
    const std::vector<int64_t>& modelShape,
    float                       minConfidence);

} // namespace nudenet_v3

#endif //CENSORCORE_V3_H
