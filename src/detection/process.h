#ifndef CENSORCORE_PROCESS_H
#define CENSORCORE_PROCESS_H

#include <string>
#include <vector>

#include "detection_types.h"
#include "../config/censor_config.h"
#include "../box/box.h"

/**
 * Turns detections into censor boxes.
 *
 * Keeps detections whose label is in features_to_censor and whose score
 * reaches its min_probability. Shapes start from the detection's outline (or
 * its box when it has none): DEFAULT/MASK use it as is, ELLIPSE, CIRCLE and
 * RECTANGLE are fitted to it. The result is clipped to the clip_to outlines.
 *
 * @param stageOrder  order in which stages are converted (pipeline order)
 */
std::vector<Box> buildBoxes(
    const StageDetections           &detections,
    const std::vector<std::string>  &stageOrder,
    double                          timestamp,
    const CensorConfig              &config);

/** Builds one censor box from a shape, applying margins, timing, overlay and clipping. */
Box toBox(
    const std::vector<cv::Point>                &points,
    const std::string                           &label,
    float                                       score,
    const std::vector<std::vector<cv::Point>>   &clipTo,
    double                                      timestamp,
    const CensorConfig                          &config);

#endif //CENSORCORE_PROCESS_H
