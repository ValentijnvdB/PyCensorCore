#ifndef CENSORCORE_CENSOR_H
#define CENSORCORE_CENSOR_H

#include <vector>

#include "box/box.h"
#include "config/censor_config.h"



/**
 * Expands a polygon (given as flat [x1,y1, x2,y2, ...] coords) outward from
 * its centroid by (offsetX, offsetY). Always rounds to integers.
 *
 * @param points   Flat list of (x, y) pairs as {x1, y1, x2, y2, ...}
 * @param offsetX  Expansion amount in the x direction
 * @param offsetY  Expansion amount in the y direction
 * @return         Expanded points as std::vector<int>
 */
std::vector<cv::Point> expandShape(
    const std::vector<int> &points,
    float offsetX,
    float offsetY);

/**
 * Applies the censor boxes in-place on image.
 */
void applyCensorBoxes(cv::Mat &image, std::vector<Box> &boxes, const CensorConfig &config);


#endif //CENSORCORE_CENSOR_H
