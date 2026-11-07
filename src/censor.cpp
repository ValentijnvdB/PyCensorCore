#include "censor.h"
#include "config/censor_config.h"

#include <vector>
#include <algorithm>

#include "draw/border.h"
#include "draw/draw.h"
#include "draw/overlay.h"
#include "draw/inverse.h"
#include "box/box_utils.h"
#include "draw/watermark.h"


// ---------------------------- Apply censor ----------------------------

void applyCensorBoxes(cv::Mat &image, std::vector<Box> &boxes, const CensorConfig &config)
{
    // sort the boxes on their priority
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        return a.censor_priority < b.censor_priority;
    });

    // split into inverse and normal boxes, and note the ones that need a border.
    // Pointers, not copies: this runs per video frame and a Box carries strings and a polygon.
    std::vector<const Box*> inverse_boxes;
    std::vector<const Box*> normal_boxes;
    std::vector<const Box*> w_border;
    for (const Box& b : boxes) {
        (b.inverse ? inverse_boxes : normal_boxes).push_back(&b);
        if (b.border.has_value())
            w_border.push_back(&b);
    }

    // First, we apply the inverse censor
    if (!inverse_boxes.empty() || config.force_inverse_censor) {
        applyInverseCensorImage(image, inverse_boxes, config);
    }

    // Second, apply normal censor
    for (const Box* b : normal_boxes) {
        drawCensorBox(image, *b);
    }

    // Borders, merged where they overlap. Only merging needs copies.
    if (config.merge_overlapping_borders && w_border.size() > 1) {
        std::vector<Box> to_merge;
        to_merge.reserve(w_border.size());
        for (const Box* b : w_border) to_merge.push_back(*b);

        std::vector<Box> merged;
        mergeBoxes(std::move(to_merge), merged);
        for (const Box& b : merged) {
            auto [color, thickness] = b.border.value();
            drawBorder(image, b.polygon, color, thickness);
        }
    } else {
        for (const Box* b : w_border) {
            auto [color, thickness] = b->border.value();
            drawBorder(image, b->polygon, color, thickness);
        }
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
