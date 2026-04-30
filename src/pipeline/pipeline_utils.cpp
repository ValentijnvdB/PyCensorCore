#include "pipeline_utils.h"

#include <fstream>

#include "../censor.h"
#include "../detection/detection_types.h"
#include "../detection/process.h"


std::vector<Detection> filterFeatures(
    const std::vector<Detection>& features,
    std::map<std::string, CensorBox>& featuresToCensor)
{
    std::vector<Detection> result;
    for (auto& f : features) {
        if (featuresToCensor.find(f.label) == featuresToCensor.end()) continue;
        if (f.score < featuresToCensor[f.label].min_probability)      continue;
        result.emplace_back(f);
    }
    return result;
}

std::vector<Body> filterBodies(const std::vector<Body>& bodies, const float confThreshold)
{
    std::vector<Body> result;
    for (auto& body : bodies) {
        if (body.score < confThreshold) continue;
        result.emplace_back(body);
    }
    return result;
}

Box convertEyes(const Eye& eye, const std::vector<Body> &bodies, const double timestamp, const CensorConfig &config) {
    return toBox(
        eye.eyeShape,
        eye.label,
        1.0f,
        bodies,
        timestamp,
        config
    );
}

Box convertBody(const Body& body, const double timestamp, const CensorConfig &config) {
    return toBox(
        body.bodyShape,
        "FULL_BODY",
        body.score,
        {},
        timestamp,
        config);
}