#ifndef CENSORCORE_BOX_H
#define CENSORCORE_BOX_H

#include <variant>

#include "../config/censor_config.h"


struct Box {
    double start;
    double end;
    std::variant<CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug> censor_style;
    std::string label;
    std::string overlay;
    std::optional<std::variant<OvText, OvSticker>> overlay_config;
    std::optional<Border> border;
    bool inverse;
    std::vector<cv::Point> polygon;
    float score;
    int censor_priority;
};

/**
 * Create a Box struct with points that from the boundary of the polygon
 */
Box createBox(
    double start,
    double end,
    const std::variant<CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug>& censor_style,
    const std::string &label,
    const std::string &overlay,
    const std::optional<std::variant<OvText, OvSticker>> &overlay_config,
    const std::optional<Border> &border,
    bool inverse,
    const std::vector<cv::Point> &points,
    const Shape &shape,
    float score
);


#endif //CENSORCORE_BOX_H