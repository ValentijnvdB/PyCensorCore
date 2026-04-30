#ifndef CENSORCORE_PARALLEL_H
#define CENSORCORE_PARALLEL_H

#include "detection.h"

class ParallelAnalyzer : public ImageDetector {
public:
    explicit ParallelAnalyzer(
        GenericNudeNet * nudenet,
        BlockingQueue<OptionalNudeNetRequest> * nudenetQueue,
        BlockingQueue<OptionalHDRequest> * hdQueue,
        BlockingQueue<OptionalEDRequest> * edQueue
        ): ImageDetector(nudenet, nudenetQueue, hdQueue, edQueue) {}

    bool analyze(std::shared_ptr<Job> &job, ImageDetectionOutput &detection) override;
};
#endif //CENSORCORE_PARALLEL_H
