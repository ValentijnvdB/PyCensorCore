//
// Created by valentijn on 08-04-2026.
//

#ifndef CENSORCORE_V3_H
#define CENSORCORE_V3_H
#include "generic.h"

// ---------------------------------------------------------------------------
// NudeNetV3
//
// Prepare, run and postprocess nudenet version 3 (RetinaNet-based ONNX model).
//
// prepareImage  : BGR → RGB, resize with aspect-ratio preservation + 32-align,
//                 normalize to [0,1], store in NCHW layout {1, 3, H, W}.
// runInference  : delegates to runDetectorV3.
// postprocess   : delegates to postprocessV3 (modelShape passed through for
//                 coordinate rescaling from model-space back to image-space).
// ---------------------------------------------------------------------------

class NudeNetV3 : public GenericNudeNet {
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

#endif //CENSORCORE_V3_H
