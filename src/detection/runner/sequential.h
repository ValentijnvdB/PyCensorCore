#ifndef CENSORCORE_SEQUENTIAL_H
#define CENSORCORE_SEQUENTIAL_H

#include "detection.h"

class SequentialAnalyzer : public ImageDetector {
public:
    explicit SequentialAnalyzer(
        GenericNudeNet*                           nudenet,
        BlockingQueue<OptionalNudeNetRequest>*    nudenetQueue,
        BlockingQueue<OptionalHDRequest>*         hdQueue,
        BlockingQueue<OptionalEDRequest>*         edQueue
    ) : ImageDetector(nudenet, nudenetQueue, hdQueue, edQueue) {}

    bool analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) override;
};

#endif //CENSORCORE_SEQUENTIAL_H
