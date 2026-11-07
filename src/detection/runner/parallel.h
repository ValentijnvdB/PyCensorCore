#ifndef CENSORCORE_PARALLEL_H
#define CENSORCORE_PARALLEL_H

#include "detection.h"

/** Submits features and bodies at the same time, then waits for both. */
class ParallelAnalyzer : public ImageDetector {
public:
    using ImageDetector::ImageDetector;

    bool analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) override;
};

#endif //CENSORCORE_PARALLEL_H
