#include "overlay.h"

#include <random>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/types.hpp>

#include "../config/censor_config.h"

// -------------------------------- Polygon helpers --------------------------------

static cv::Point2f polygonCentroid(const std::vector<cv::Point>& polygon) {
    float cx = 0, cy = 0;
    for (const auto& p : polygon) {
        cx += p.x;
        cy += p.y;
    }
    cx /= polygon.size();
    cy /= polygon.size();
    return {cx, cy};
}

struct Bounds { int minX, minY, maxX, maxY; };

static Bounds polygonBounds(const std::vector<cv::Point>& polygon) {
    int minX = polygon[0].x, minY = polygon[0].y;
    int maxX = polygon[0].x, maxY = polygon[0].y;
    for (const auto& p : polygon) {
        minX = std::min(minX, p.x);
        minY = std::min(minY, p.y);
        maxX = std::max(maxX, p.x);
        maxY = std::max(maxY, p.y);
    }
    return {minX, minY, maxX, maxY};
}

// -------------------------------- Random helpers --------------------------------

static float randomUniform(float lo, float hi) {
    static std::mt19937 rng{std::random_device{}()};
    return std::uniform_real_distribution<float>{lo, hi}(rng);
}

// -------------------------------- Apply functions --------------------------------

void applyTextOverlay(cv::Mat &image, const std::variant<OvText, OvSticker>& config,
    const std::string& text, const std::vector<cv::Point>& polygon)
{
    if (!std::holds_alternative<OvText>(config))
        return;

    const auto& ovConfig = std::get<OvText>(config);

    if (ovConfig.values.empty())
        return;

    const auto centroid = polygonCentroid(polygon);
    const int centerX = static_cast<int>(centroid.x);
    const int centerY = static_cast<int>(centroid.y);
    const float angle = randomUniform(-15.0f, 15.0f);

    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, ovConfig.font, ovConfig.font_scale, ovConfig.thickness, &baseline);
    const int textWidth  = textSize.width;
    const int textHeight = textSize.height;

    // Draw text onto a temporary mask
    cv::Mat textMask = cv::Mat::zeros(textHeight + 20, textWidth + 20, CV_8UC3);
    cv::putText(textMask, text,
                cv::Point(10, textHeight + 10),
                ovConfig.font,
                ovConfig.font_scale,
                ovConfig.color,
                ovConfig.thickness,
                cv::LINE_AA);

    // Rotate the mask
    const cv::Point2f maskCenter(textMask.cols / 2.0f, textMask.rows / 2.0f);
    cv::Mat rotMat = cv::getRotationMatrix2D(maskCenter, angle, 1.0);
    cv::Mat rotatedText;
    cv::warpAffine(textMask, rotatedText, rotMat, textMask.size(),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT);

    // Compute placement offsets
    const int xOffset = centerX - textMask.cols / 2;
    const int yOffset = centerY - textMask.rows / 2;

    // Clip to image bounds
    const int x0 = std::max(0, xOffset);
    const int y0 = std::max(0, yOffset);
    const int x1 = std::min(image.cols, xOffset + rotatedText.cols);
    const int y1 = std::min(image.rows, yOffset + rotatedText.rows);

    if (x0 >= x1 || y0 >= y1)
        return;

    // Composite: copy non-black pixels from rotatedText onto image
    cv::Mat roiDst  = image(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    cv::Mat roiSrc  = rotatedText(cv::Rect(x0 - xOffset, y0 - yOffset, x1 - x0, y1 - y0));
    cv::Mat mask;
    cv::cvtColor(roiSrc, mask, cv::COLOR_BGR2GRAY);
    roiSrc.copyTo(roiDst, mask);
}


void applyStickerOverlayAlpha(cv::Mat &image,
                              const cv::Mat &stickerResized,
                              const cv::Mat &alphaResized,
                              int xOffset, int yOffset,
                              int newW, int newH) {
    // Clip to image bounds
    const int x0 = std::max(0, xOffset);
    const int y0 = std::max(0, yOffset);
    const int x1 = std::min(image.cols, xOffset + newW);
    const int y1 = std::min(image.rows, yOffset + newH);

    if (x0 >= x1 || y0 >= y1)
        return;

    const int sx = x0 - xOffset;
    const int sy = y0 - yOffset;
    const int w  = x1 - x0;
    const int h  = y1 - y0;

    cv::Mat roi         = image(cv::Rect(x0, y0, w, h));
    cv::Mat stickerRoi  = stickerResized(cv::Rect(sx, sy, w, h));
    cv::Mat alphaRoi    = alphaResized(cv::Rect(sx, sy, w, h));

    // Normalize alpha to [0, 1] as float
    cv::Mat alpha;
    alphaRoi.convertTo(alpha, CV_32F, 1.0 / 255.0);

    // Blend each channel
    std::vector<cv::Mat> roiChannels, stickerChannels;
    cv::split(roi, roiChannels);
    cv::split(stickerRoi, stickerChannels);

    for (int c = 0; c < 3; ++c) {
        cv::Mat roiF, stickerF;
        roiChannels[c].convertTo(roiF, CV_32F);
        stickerChannels[c].convertTo(stickerF, CV_32F);

        cv::Mat blended = (1.0f - alpha).mul(roiF) + alpha.mul(stickerF);
        blended.convertTo(roiChannels[c], CV_8U);
    }

    cv::merge(roiChannels, roi);
    roi.copyTo(image(cv::Rect(x0, y0, w, h)));
}


void applyStickerOverlay(cv::Mat &image, const std::variant<OvText, OvSticker>& config,
    const std::string& sticker_path, const std::vector<cv::Point>& polygon) {
    if (!std::holds_alternative<OvSticker>(config))
        return;


    cv::Mat stickerImage = cv::imread(sticker_path, cv::IMREAD_UNCHANGED);
    if (stickerImage.empty())
        return;

    const int stickerChannels = stickerImage.channels();

    const auto [minX, minY, maxX, maxY] = polygonBounds(polygon);
    const int box_width  = maxX - minX;
    const int box_height = maxY - minY;

    const int sticker_h = stickerImage.rows;
    const int sticker_w = stickerImage.cols;
    const float aspect = static_cast<float>(sticker_w) / sticker_h;

    int new_w, new_h;
    if (static_cast<float>(box_width) / sticker_w < static_cast<float>(box_height) / sticker_h) {
        new_w = box_width;
        new_h = static_cast<int>(new_w / aspect);
    } else {
        new_h = box_height;
        new_w = static_cast<int>(new_h * aspect);
    }

    if (new_w <= 0 || new_h <= 0)
        return;

    const int x_offset = minX + (box_width  - new_w) / 2;
    const int y_offset = minY + (box_height - new_h) / 2;

    if (stickerChannels == 4) {
        // Split BGR and alpha, resize each independently
        cv::Mat bgr, alpha;
        cv::mixChannels({stickerImage}, std::vector<cv::Mat>{bgr = cv::Mat(stickerImage.rows, stickerImage.cols, CV_8UC3)},
                        {0,0, 1,1, 2,2});
        cv::extractChannel(stickerImage, alpha, 3);

        cv::Mat bgrResized, alphaResized;
        cv::resize(bgr,   bgrResized,   {new_w, new_h}, 0, 0, cv::INTER_LINEAR);
        cv::resize(alpha, alphaResized, {new_w, new_h}, 0, 0, cv::INTER_LINEAR);

        applyStickerOverlayAlpha(image, bgrResized, alphaResized, x_offset, y_offset, new_w, new_h);
    } else {
        cv::Mat stickerResized;
        cv::resize(stickerImage, stickerResized, {new_w, new_h}, 0, 0, cv::INTER_LINEAR);

        // Clip to image bounds
        const int x0 = std::max(0, x_offset);
        const int y0 = std::max(0, y_offset);
        const int x1 = std::min(image.cols, x_offset + new_w);
        const int y1 = std::min(image.rows, y_offset + new_h);

        if (x0 < x1 && y0 < y1) {
            stickerResized(cv::Rect(x0 - x_offset, y0 - y_offset, x1 - x0, y1 - y0))
                .copyTo(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)));
        }
    }
}


void applyOverlay(cv::Mat &image, const Box &box) {
    if (box.overlay.empty())
        return;

    if (!box.overlay_config.has_value())
        return;

    const auto config = box.overlay_config.value();

    if (std::holds_alternative<OvText>(config))
        applyTextOverlay(image, config, box.overlay, box.polygon);

    else if (std::holds_alternative<OvSticker>(config))
        applyStickerOverlay(image, config, box.overlay, box.polygon);

}
