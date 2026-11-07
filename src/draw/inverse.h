#ifndef CENSORCORE_INVERSE_H
#define CENSORCORE_INVERSE_H

#include <opencv2/core.hpp>
#include <vector>

#include "../box/box.h"
#include "../config/censor_config.h"


/**
 * Apply inverse censoring to the image in-place.
 * The area inside the box polygons is kept as-is; everything outside is censored.
 *
 * @param image  Image to modify in-place
 * @param boxes  Boxes whose polygons mark the regions to preserve
 * @param config Censoring configuration (inverse_censor_style is used)
 */
void applyInverseCensorImage(cv::Mat& image, const std::vector<const Box*>& boxes, const CensorConfig& config);


#endif //CENSORCORE_INVERSE_H