#ifndef CENSORCORE_CENSOR_H
#define CENSORCORE_CENSOR_H

#include <vector>

#include "box/box.h"
#include "config/censor_config.h"



/**
 * Applies the censor boxes in-place on image.
 */
void applyCensorBoxes(cv::Mat &image, std::vector<Box> &boxes, const CensorConfig &config);


#endif //CENSORCORE_CENSOR_H
