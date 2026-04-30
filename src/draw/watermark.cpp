#include "watermark.h"

#include <opencv2/imgproc.hpp>

void annotate_image(cv::Mat &image, const std::string &text, const int index = 0, double factor = 0.5) {
    const auto size = image.size();
    int baseline = 0;
    const cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_COMPLEX, 1, 2, &baseline);

    const int maskWidth  = textSize.width + 20;
    const int maskHeight = textSize.height + 20;

    // Available space at this index slot
    constexpr int posX = 0;
    const int availableWidth  = size.width - posX;
    const int availableHeight = size.height - (20*index);

    // Compute the maximum factor that fits, and reduce if needed
    const double maxFactor = std::min(
        static_cast<double>(availableWidth)  / maskWidth,
        static_cast<double>(availableHeight) / maskHeight
    );
    if (maxFactor <= 0) return; // no space at all
    if (factor > maxFactor) factor = maxFactor;

    cv::Mat textMask = cv::Mat::zeros(maskHeight, maskWidth, CV_8UC3);
    cv::putText(textMask, text,
                cv::Point(10, textSize.height+10),
                cv::FONT_HERSHEY_COMPLEX,
                1,
                {0, 0, 255},
                2,
                cv::LINE_AA);

    cv::Mat sizedDown;
    cv::resize(textMask, sizedDown, cv::Size(), factor, factor);

    const int posY = size.height - (20*index) - sizedDown.size().height;

    cv::Mat mask;
    cv::cvtColor(sizedDown, mask, cv::COLOR_BGR2GRAY);
    cv::threshold(mask, mask, 1, 255, cv::THRESH_BINARY);

    auto roiImage = image(cv::Rect(posX, posY, sizedDown.size().width, sizedDown.size().height));
    sizedDown.copyTo(roiImage, mask);
}


void applyWatermark(cv::Mat &image) {
    annotate_image(image, "Censored using CensorTool", 0, 0.6);

}

