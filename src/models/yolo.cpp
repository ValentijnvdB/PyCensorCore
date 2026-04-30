#include "yolo.h"

#include <opencv2/imgproc.hpp>

/**
 * Turns the image into a CHW float32 tenor, ready to run YOLO based models
 * @param image the image
 * @param targetShape Shape of the resized image (BCHW).
 * @return the prepared image
 */
std::vector<float> prepareImageForYolo(
    const cv::Mat&              image,
    const std::vector<int64_t>& targetShape) {
    const int targetH = static_cast<int>(targetShape[2]);
    const int targetW = static_cast<int>(targetShape[3]);
    const int channels = static_cast<int>(targetShape[1]);

    // image -> CHW float32 tensor
    cv::Mat resized;
    cv::resize(image, resized, {targetW, targetH});

    cv::Mat rgb;
    if (resized.channels() == 1)
        cv::cvtColor(resized, rgb, cv::COLOR_GRAY2RGB);
    else
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0); // [0, 1]

    // HWC → CHW
    std::vector<float> inputData(channels * targetH * targetW);
    std::vector<cv::Mat> chans(channels);
    for (int c = 0; c < channels; ++c)
        chans[c] = cv::Mat(targetH, targetW, CV_32F,
                           inputData.data() + c * targetH * targetW);
    cv::split(rgb, chans);

    return inputData;
}
