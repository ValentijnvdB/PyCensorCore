#include "parallel.h"

bool ParallelAnalyzer::analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) {
    if (job->cancelled.load()) return false;

    const bool need_features = !detection.features.has_value();
    // only run body segmentation if (bodies is empty OR override is true) AND override is not false
    const bool need_bodies = (!detection.bodies.has_value() || (job->config.has_body_seg_override && job->config.body_seg_override))
                                 && !(job->config.has_body_seg_override && !job->config.body_seg_override);
    const bool need_eyes = !detection.eyes.has_value() && wantsEyes(job->config);

    // Submit both requests before waiting on either.
    Pending features, bodies;
    if (need_features) features = submitFeatures(*job);
    if (need_bodies)   bodies   = submitBodies(*job);

    if (need_features) {
        if (!collectFeatures(*job, detection, features)) return false;
        // Eye detection depends on the faces found by NudeNet.
        if (need_eyes) detectEyes(job, detection);
    }

    if (need_bodies && !collectBodies(*job, detection, bodies)) return false;

    return true;
}
