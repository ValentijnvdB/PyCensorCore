#ifndef CENSORCORE_GENERIC_NUDENET_H
#define CENSORCORE_GENERIC_NUDENET_H

#include "../../detection/detection_types.h"
#include "../../config/censor_config.h"

class GenericNudeNet {
public:
    virtual ~GenericNudeNet() = default;

    virtual void prepareImage(
        const cv::Mat&          image,
        int                     targetSize,
        std::vector<float>&     outData,
        std::vector<int64_t>&   outShape) = 0;

    virtual DetectorOutput runInference(
        std::vector<float>&         inputData,
        const std::vector<int64_t>& inputShape) = 0;

    virtual std::vector<Detection> postprocess(
        const DetectorOutput&       output,
        const cv::Size&             originalSize,
        const std::vector<int64_t>& modelShape,
        double                      timestamp,
        const CensorConfig&         config) = 0;
};

#endif //CENSORCORE_GENERIC_NUDENET_H
