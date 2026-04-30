#include "border.h"
#include "draw.h"


void drawBorder(const cv::Mat &image, const std::vector<cv::Point> &shape, const cv::Scalar &color, const int thickness) {
    drawBar(image, shape, color, thickness);
}
