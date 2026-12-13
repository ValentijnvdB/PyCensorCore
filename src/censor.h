#ifndef CENSORCORE_CENSOR_H
#define CENSORCORE_CENSOR_H

#include <vector>

#include "box/box.h"
#include "config/censor_config.h"



/**
 * Applies the censor boxes in-place on image.
 */
/// The boxes to draw: overlapping boxes with the same style (and options) as one box over their combined area, for
/// the styles config.merge_overlapping_areas allows. Keeps the draw order.
std::vector<Box> mergeOverlappingAreas(const std::vector<const Box*>& boxes, const CensorConfig& config);

void applyCensorBoxes(cv::Mat &image, std::vector<Box> &boxes, const CensorConfig &config);


#endif //CENSORCORE_CENSOR_H
