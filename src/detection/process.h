#ifndef CENSORCORE_PROCESS_H
#define CENSORCORE_PROCESS_H
#include "detection_types.h"
#include "../config/censor_config.h"
#include "../box/box.h"

/**
 * Processes a Detection into a Box by applying the relevant CensorBox config.
 *
 * Returns std::nullopt if the detection's label is not in features_to_censor,
 * or if its score is below the configured min_probability threshold.
 *
 * @param detection  The detection to process
 * @param bodies     Polygons representing the outlines of all bodies in the frame
 * @param timestamp  The timestamp that will used for the Box
 * @param config     The censoring configuration
 * @return           A Box if the detection should be censored, otherwise std::nullopt
 */
Box toBox(
    const Detection &detection,
    const std::vector<Body> &bodies,
    double timestamp,
    const CensorConfig &config
);

Box toBox(
    const std::vector<cv::Point>    &points,
    const std::string               &label,
    float                           score,
    const std::vector<Body>         &bodies,
    double                          timestamp,
    CensorConfig                    config);
#endif //CENSORCORE_PROCESS_H
