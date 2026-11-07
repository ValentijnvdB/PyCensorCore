#include "parallel.h"

bool ParallelAnalyzer::analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) {
    if (job->cancelled.load()) return false;

    const bool need_features = !detection.features.has_value();
    // Features are not known yet, so run body segmentation whenever the config might need it.
    const bool need_bodies = !detection.bodies.has_value() && bodySegNeed(job->config) != BodySegNeed::No;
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
