#include "draw.h"

#include "ai_remove.h"
#include "custom_style.h"

/**
 * Create a mask where the area inside points is marked
 * @param bbox the size of the mask
 * @param points the area to mark
 * @return the mask
 */
cv::Mat createMask(const cv::Rect bbox, const std::vector<cv::Point> &points) {
    cv::Mat mask = cv::Mat::zeros(bbox.size(), CV_8UC1);
    std::vector<cv::Point> shifted;
    shifted.reserve(points.size());
    for (const auto &p : points)
        shifted.emplace_back(p.x - bbox.x, p.y - bbox.y);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{shifted}, cv::Scalar(255));

    return mask;
}
/**
 * Blur an area on the image
 * @param image The image to apply to blur on
 * @param points Vector of cv::Point
 * @param blur_strength The strength of the blur (must be positive and odd for GaussianBlur)
 * @return the image with the blur applied
 */
void blurArea(const cv::Mat& image, const std::vector<cv::Point> &points, int blur_strength) {
    if (points.size() < 3)
        return;

    // Ensure ksize is odd and at least 1
    if (blur_strength % 2 == 0)
        blur_strength += 1;
    blur_strength = std::max(1, blur_strength);

    // Bounding rect of the polygon (clipped to image bounds)
    cv::Rect bbox = cv::boundingRect(points) & cv::Rect(0, 0, image.cols, image.rows);
    if (bbox.empty())
        return;

    // Build a mask for the polygon, same size as the bounding rect
    // Offset points so they are relative to the bounding rect origin
    auto mask = createMask(bbox, points);

    // Blur the ROI
    cv::Mat roi = image(bbox);
    cv::Mat blurred_roi;
    cv::blur(roi, blurred_roi, cv::Size(blur_strength, blur_strength));

    // Copy only the masked pixels back in-place
    blurred_roi.copyTo(roi, mask);
}

/**
 * Pixelates an area on the image
 * @param image The source image
 * @param points Vector of cv::Point
 * @param factor The size of the pixel blocks (e.g., 10 means 10x10 blocks)
 * @return The image with the area pixelated
 */
cv::Mat pixelateArea(cv::Mat image, const std::vector<cv::Point>& points, const int factor) {
    if (points.size() < 3 || factor <= 1)
        return image;

    // Clip bounding rect to image bounds
    const cv::Rect bbox = cv::boundingRect(points) & cv::Rect(0, 0, image.cols, image.rows);
    if (bbox.empty())
        return image;

    const cv::Mat mask = createMask(bbox, points);

    // Compute small size relative to bbox, not the full image
    const cv::Size small_size(std::max(1, bbox.width / factor), std::max(1, bbox.height / factor));

    cv::Mat roi = image(bbox);

    // Shrink and scale back up
    cv::Mat temp;
    cv::resize(roi, temp, small_size, 0, 0, cv::INTER_LINEAR);
    cv::Mat pixelated;
    cv::resize(temp, pixelated, bbox.size(), 0, 0, cv::INTER_NEAREST);

    pixelated.copyTo(roi, mask);

    return image;
}

/**
 * Draws a polygon on the image based on a flat vector of points.
 * @param image The source image
 * @param points Vector of cv::Point
 * @param color The BGR color to use
 * @param thickness Line thickness (or cv::FILLED)
 * @return The image with the polygon drawn
 */
cv::Mat drawBar(cv::Mat image, const std::vector<cv::Point> &points, const cv::Scalar &color, const int thickness) {
    if (points.size() < 2) return image;

    // prepare
    const std::vector<std::vector<cv::Point>> contours = { points };

    if (thickness == cv::FILLED) {
        // Use fillPoly for a solid shape
        cv::fillPoly(image, contours, color);
    } else {
        // Use polylines for a border
        cv::polylines(image, contours, true, color, thickness);
    }

    return image;
}

cv::Mat drawDebug(const cv::Mat &image, const Box &box) {
    // det.box is [x, y, w, h]
    const cv::Rect rect = cv::boundingRect(box.polygon);

    auto [color] = std::get<CsDebug>(box.censor_style);

    // Draw the rectangle (thickness 3)
    cv::rectangle(image, rect, color, 3);

    // Prepare the label text: "LABEL 0.85"
    const std::string labelText = box.label + " " + std::to_string(box.score).substr(0, 4);

    // Draw a small background box for the text to make it readable
    int baseline = 0;
    const cv::Size textSize = cv::getTextSize(labelText, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
    cv::rectangle(image, cv::Point(rect.x, rect.y - textSize.height - 5),
                  cv::Point(rect.x + textSize.width, rect.y), color, cv::FILLED);

    // Write text on top
    cv::putText(image, labelText, cv::Point(rect.x, rect.y - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);

    return image;
}


/**
 * Apply the box on image (in-place)
 * @param image the image
 * @param box the box
 */
void drawCensorBox(cv::Mat &image, const Box &box) {

    if (image.empty())  return;

    if (std::holds_alternative<CsBlur>(box.censor_style)) {
        auto [strength] = std::get<CsBlur>(box.censor_style);
        blurArea(image, box.polygon, strength);
    }
    else if (std::holds_alternative<CsBar>(box.censor_style)) {
        auto [color] = std::get<CsBar>(box.censor_style);
        drawBar(image, box.polygon, color);
    }
    else if (std::holds_alternative<CsPixel>(box.censor_style)) {
        auto [factor] = std::get<CsPixel>(box.censor_style);
        pixelateArea(image, box.polygon, factor);
    }
    else if (std::holds_alternative<CsAIRemove>(box.censor_style)) {
        auto [comfy_host, comfy_port, comfy_workflow] = std::get<CsAIRemove>(box.censor_style);
        removeFeature(image, box.polygon, comfy_host, comfy_port, comfy_workflow);
    }
    else if (std::holds_alternative<CsDebug>(box.censor_style)) {
        drawDebug(image, box);
    }
    else if (std::holds_alternative<CsCustom>(box.censor_style)) {
        customCensorArea(image, box, std::get<CsCustom>(box.censor_style));
    }



}
