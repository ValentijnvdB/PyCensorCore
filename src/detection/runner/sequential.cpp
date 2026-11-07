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

    if (((need_bodies && requiresBodySegmentation(detection.features.value(), job->config.features_to_censor))
        || (job->config.has_body_seg_override && job->config.body_seg_override))
        && !(job->config.has_body_seg_override && !job->config.body_seg_override))
    {
        auto pending = submitBodies(*job);
        if (!collectBodies(*job, detection, pending)) return false;
    }

    if (need_eyes) detectEyes(job, detection);

    return true;
}
