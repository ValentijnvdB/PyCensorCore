#ifndef CENSORCORE_MAIN_NUDENET_H
#define CENSORCORE_MAIN_NUDENET_H

#include "../../detection/detection_types.h"
#include "../../config/censor_config.h"
#include "generic.h"


class NudeNet {
public:
    explicit NudeNet(int version);

    void prepareImage(
            const cv::Mat&          image,
            int                     targetSize,
            std::vector<float>&     outData,
            std::vector<int64_t>&   outShape) const;

    DetectorOutput runInference(
        std::vector<float>&         inputData,
        const std::vector<int64_t>& inputShape) const;

    [[nodiscard]] std::vector<Detection> postprocess(
        const DetectorOutput&       output,
        const cv::Size&             originalSize,
        const std::vector<int64_t>& modelShape,
        double                      timestamp,
        const CensorConfig&         config) const;

private:
    int _nudenetVersion = 3;
    std::unique_ptr<GenericNudeNet> _nudenet;
};

#endif //CENSORCORE_MAIN_NUDENET_H
