#ifndef CENSORCORE_EYE_DETECTION_H
#define CENSORCORE_EYE_DETECTION_H

#include <vector>

#include <opencv2/core.hpp>

#include "../../detection/detection_types.h"

FaceCrop preprocessFaceCrop(const cv::Mat& faceCrop, const cv::Rect& faceRect);

DetectorOutput runDetectorED(
    std::vector<float>&         inputData,
    const std::vector<std::int64_t>& inputShape);

#endif //CENSORCORE_EYE_DETECTION_H
