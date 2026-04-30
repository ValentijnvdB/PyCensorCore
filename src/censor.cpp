#include "censor.h"
#include "config/censor_config.h"

#include <vector>
#include <algorithm>

#include "draw/border.h"
#include "draw/draw.h"
#include "draw/overlay.h"
#include "draw/inverse.h"
#include "box/box_utils.h"
#include "config/general_config.h"
#include "draw/watermark.h"


// ---------------------------- Apply censor ----------------------------

void applyCensorBoxes(cv::Mat &image, std::vector<Box> &boxes, const CensorConfig &config)
{
    // sort the boxes on their priority
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        return a.censor_priority < b.censor_priority;
    });

    // split into inverse and normal boxes
    // and store the ones that need a border
    std::vector<Box> inverse_boxes;
    std::vector<Box> normal_boxes;
    std::vector<Box> w_border;
    for (const Box& b : boxes) {
        if (b.inverse) {
            inverse_boxes.emplace_back(b);
        } else {
            normal_boxes.emplace_back(b);
        }

        if (b.border.has_value()) {
            w_border.emplace_back(b);
        }
    }

    // First, we apply the inverse censor
    if (!inverse_boxes.empty() || config.force_inverse_censor) {
        applyInverseCensorImage(image, inverse_boxes, config);
    }

    // Second, apply normal censor
    for (const Box& b : normal_boxes) {
        drawCensorBox(image, b);
    }

    // merge overlapping borders
    if (config.merge_overlapping_borders) {
        std::vector<Box> result;
        mergeBoxes(w_border, result);
        w_border = result;
    }

    for (const Box& b : w_border) {
        auto [color, thickness] = b.border.value();
        drawBorder(image, b.polygon, color, thickness);
    }

    // apply overlay
    if (config.enable_overlays) {
        for (const Box& b : boxes) {
            applyOverlay(image, b);
        }
    }

    // watermark
    if (config.enable_watermark) applyWatermark(image);
}
