#ifndef CENSORCORE_V2_H
#define CENSORCORE_V2_H

#include "generic.h"
// ---------------------------------------------------------------------------
// NudeNetV2
//
// Prepare, run and postprocess nudenet version 2 (RetinaNet-based ONNX model).
//
// prepareImage  : resize uniformly by scale → zero-pad to targetSize×targetSize
//                 → subtract ImageNet BGR means [103.939, 116.779, 123.68]
//                 → store as NHWC float32 {1, targetSize, targetSize, 3}.
// runInference  : delegates to runDetectorV2.
// postprocess   : delegates to postprocessV2, dividing box coords by _lastScale
//                 to map them back to original-image space.
// ---------------------------------------------------------------------------


class NudeNetV2 : public GenericNudeNet {
public:
    void prepareImage(
        const cv::Mat&          image,
        int                     targetSize,
        std::vector<float>&     outData,
        std::vector<int64_t>&   outShape) override;

    DetectorOutput runInference(
        std::vector<float>&         inputData,
        const std::vector<int64_t>& inputShape) override;

    std::vector<Detection> postprocess(
        const DetectorOutput&       output,
        const cv::Size&             originalSize,
        const std::vector<int64_t>& modelShape,
        double                      timestamp,
        const CensorConfig&         config) override;
};

#endif //CENSORCORE_V2_H
