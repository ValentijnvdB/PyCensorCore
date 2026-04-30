#ifndef CENSORCORE_WATERMARK_H
#define CENSORCORE_WATERMARK_H

#include <string>

#include <opencv2/core/types.hpp>

const std::string GITHUB_LOGO = "./assets/github_logo.png";

void applyWatermark(cv::Mat &image);

#endif //CENSORCORE_WATERMARK_H
