#ifndef CENSORCORE_HD_POSTPROCESS_H
#define CENSORCORE_HD_POSTPROCESS_H

#include <vector>
#include <opencv2/core.hpp>
#include "../../detection/detection_types.h"

/**
 * @brief Postprocesses the raw YOLO26-seg output into outer boundary polygons.
 *
 * Each Body in the returned vector contains:
 *   - bodyShape: flat {x0, y0, x1, y1, ...} polygon in *original image* pixels.
 *   - score:     confidence of the detection.
 *
 * All detections present in raw are processed; confidence filtering is the
 * caller's responsibility.
 *
 * @param raw         Raw model output (output0 + output1).
 * @param origSize    Original image size (before any letterbox/resize).
 * @param inputShape  Model input shape used for this image, e.g. {1,3,640,640}.
 */
std::vector<Body> postprocessHD(
    const DetectorOutput&       raw,
    const cv::Size&             origSize,
    const std::vector<int64_t>& inputShape,
    float                       minConfidence);

#endif //CENSORCORE_HD_POSTPROCESS_H