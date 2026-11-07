#include "sequential.h"

bool SequentialAnalyzer::analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) {
    if (job->cancelled.load()) return false;

    const bool need_features = !detection.features.has_value();
    const bool need_bodies   = !detection.bodies.has_value();
    const bool need_eyes     = !detection.eyes.has_value() && wantsEyes(job->config);

    if (need_features) {
        auto pending = submitFeatures(*job);
        if (!collectFeatures(*job, detection, pending)) return false;
    }

    const BodySegNeed bodies = bodySegNeed(job->config);
    if (need_bodies && (bodies == BodySegNeed::Yes ||
                        (bodies == BodySegNeed::IfFeaturesNeedIt &&
                         requiresBodySegmentation(detection.features.value(), job->config.features_to_censor))))
    {
        auto pending = submitBodies(*job);
        if (!collectBodies(*job, detection, pending)) return false;
    }

    if (need_eyes) detectEyes(job, detection);

    return true;
}
