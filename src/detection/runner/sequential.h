#ifndef CENSORCORE_SEQUENTIAL_H
#define CENSORCORE_SEQUENTIAL_H

#include "detection.h"

/** Runs features first, and body segmentation only when the features need it. */
class SequentialAnalyzer : public ImageDetector {
public:
    using ImageDetector::ImageDetector;

    bool analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) override;
};

#endif //CENSORCORE_SEQUENTIAL_H
