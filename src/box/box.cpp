#include "box.h"
#include "variant"

#include "../config/censor_config.h"

#define ELLIPSE_N_STEPS 100


std::vector<cv::Point> createEllipse(const double centerX, const double centerY,
                    const double radiusX, const double radiusY, const int steps) {
    std::vector<cv::Point> poly;
    for (int i = 0; i < steps; ++i) {
        const double angle = 2.0 * M_PI * i / steps;
        poly.emplace_back(
            centerX + radiusX * cos(angle),
            centerY + radiusY * sin(angle)
        );
    }
    return poly;
}


Box createBox(
    const double start,
    const double end,
    const std::variant<CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug>& censor_style,
    const std::string &label,
    const std::string &overlay,
    const std::optional<std::variant<OvText, OvSticker>> &overlay_config,
    const std::optional<Border> &border,
    const bool inverse,
    const std::vector<cv::Point> &points,
    const Shape &shape,
    const float score
) {
    Box box;
    box.start = start;
    box.end = end;
    box.censor_style = censor_style;
    box.label = label;
    box.overlay = overlay;
    box.overlay_config = overlay_config;
    box.border = border;
    box.inverse = inverse;
    box.score = score;
    box.censor_priority = getCensorStylePriority(censor_style);
    // -------------------- SHAPE --------------------
    if (shape == DEFAULT || shape == MASK) {
        box.polygon = points;
        return box;
    }
    const int minX = std::min_element(points.begin(), points.end(),
                                      [](const cv::Point &a, const cv::Point &b) { return a.x < b.x; })->x;
    const int maxX = std::max_element(points.begin(), points.end(),
                                      [](const cv::Point &a, const cv::Point &b) { return a.x < b.x; })->x;
    const int minY = std::min_element(points.begin(), points.end(),
                                      [](const cv::Point &a, const cv::Point &b) { return a.y < b.y; })->y;
    const int maxY = std::max_element(points.begin(), points.end(),
                                      [](const cv::Point &a, const cv::Point &b) { return a.y < b.y; })->y;

    if (shape == RECTANGLE) {
        // create a rectangle of the extremes
        box.polygon.emplace_back(minX, minY);
        box.polygon.emplace_back(maxX, minY);
        box.polygon.emplace_back(maxX, maxY);
        box.polygon.emplace_back(minX, maxY);
        return box;
    }

    // circle or ellipse
    const int centerX = (minX + maxX) / 2;
    const int centerY = (minY + maxY) / 2;
    const int radiusX = (maxX - minX) / 2;
    const int radiusY = (maxY - minY) / 2;
    if (shape == ELLIPSE) {
        box.polygon = createEllipse(centerX, centerY, radiusX, radiusY, ELLIPSE_N_STEPS);
    } else if (shape == CIRCLE) {
        const int radius = std::max(radiusX, radiusY);
        box.polygon = createEllipse(centerX, centerY, radius, radius, ELLIPSE_N_STEPS);
    } else {
        throw std::runtime_error("Unknown shape type: " + std::to_string(shape));
    }

    return box;
}




