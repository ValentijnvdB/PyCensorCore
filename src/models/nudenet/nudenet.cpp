#include "nudenet.h"

#include <iostream>

#include "v2.h"
#include "v3.h"


NudeNet::NudeNet(int version)
{
    if (version != 2 && version != 3) {
        std::cerr << "NudeNet version should be 2 or 3. Was " << version << ". Falling back to v3." << std::endl;
        version = 3;
    }
    _nudenetVersion = version;
    if (version == 3) {
        _nudenet = std::make_unique<NudeNetV3>();
    } else {
        _nudenet = std::make_unique<NudeNetV2>();
    }
}

void NudeNet::prepareImage(
    const cv::Mat &image,
    const int targetSize,
    std::vector<float> &outData,
    std::vector<int64_t> &outShape) const
{
    _nudenet->prepareImage(image, targetSize, outData, outShape);
}

DetectorOutput NudeNet::runInference(
    std::vector<float> &inputData,
    const std::vector<int64_t> &inputShape) const
{
    return _nudenet->runInference(inputData, inputShape);
}

std::vector<Detection> NudeNet::postprocess(
    const DetectorOutput &output,
    const cv::Size &originalSize,
    const std::vector<int64_t> &modelShape,
    double timestamp,
    const CensorConfig &config) const
{
    return _nudenet->postprocess(output, originalSize, modelShape, timestamp, config);
}
