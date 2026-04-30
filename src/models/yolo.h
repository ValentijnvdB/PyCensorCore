#ifndef CENSORCORE_YOLO_H
#define CENSORCORE_YOLO_H
#include <opencv2/core/mat.hpp>

/**
 * Turns the image into a CHW float32 tenor, ready to run YOLO based models
 * @param image the image
 * @param targetShape The shape of the prepared image
 * @return the prepared image
 */
std::vector<float> prepareImageForYolo(
    const cv::Mat&        image,
    const std::vector<int64_t>& targetShape);

#endif //CENSORCORE_YOLO_H
