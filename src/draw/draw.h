#ifndef CENSORCORE_DRAW_H
#define CENSORCORE_DRAW_H

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

#include "../box/box.h"

void drawCensorBox(cv::Mat &image, const Box &box);
cv::Mat drawBar(cv::Mat image, const std::vector<cv::Point> &points, const cv::Scalar &color, const int thickness=cv::FILLED);


#endif //CENSORCORE_DRAW_H
