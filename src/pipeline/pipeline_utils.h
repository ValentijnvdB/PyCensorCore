#ifndef CENSORCORE_PIPELINE_UTILS_H
#define CENSORCORE_PIPELINE_UTILS_H
#include "../detection/runner//detection.h"
#include "../box/box.h"


/**
 * Filter features. Removes features that:
 * - are not in featureToCensor, or
 * - which score is <= minProb of that feature.
 * @param features the vector of detected features
 * @param featuresToCensor featuresToCensor config map
 * @return the filtered vectored
 */
std::vector<Detection> filterFeatures(
    const std::vector<Detection>& features,
    const std::map<std::string, CensorBox>& featuresToCensor);

/**
 * Filter eyes: keeps eyes whose label is censored and whose (face) score
 * reaches that label's min_probability.
 */
std::vector<Eye> filterEyes(
    const std::vector<Eye>& eyes,
    const std::map<std::string, CensorBox>& featuresToCensor);

/**
 * Filter bodies Removes a body if its score is <= confThreshold
 * @param bodies vector of Body
 * @param confThreshold the threshold to use
 * @return The filtered vector
 */
std::vector<Body> filterBodies(const std::vector<Body>& bodies, float confThreshold);

/**
 * Convert eyes type to a Box
 * @param eye the Eye object to convert
 * @param bodies vector of bodies, in case we need to intersect
 * @param timestamp the timestamp of the screenshot
 * @param config config
 * @return the converted Box
 */
Box convertEyes(const Eye& eye, const std::vector<Body> &bodies, double timestamp, const CensorConfig &config);

/**
 * Convert Body type to a Box with label "FULL_BODY"
 * @param body the body to convert to a Box
 * @param timestamp the timestamp of the screenshot
 * @param config config
 * @return the converted Box
 */
Box convertBody(const Body& body, double timestamp, const CensorConfig &config);

#endif //CENSORCORE_PIPELINE_UTILS_H
