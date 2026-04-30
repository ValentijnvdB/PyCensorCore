#ifndef CENSORCORE_BORDER_H
#define CENSORCORE_BORDER_H

#include <opencv2/core/mat.hpp>

void drawBorder(const cv::Mat &image, const std::vector<cv::Point> &shape, const cv::Scalar &color, int thickness);

#endif //CENSORCORE_BORDER_H
