#ifndef CENSORCORE_DETECTION_H
#define CENSORCORE_DETECTION_H

#include "../detection_types.h"

#include "../../types//blocking_queue.h"
#include "../../types/job.h"

using OptionalNudeNetRequest        = std::optional<std::shared_ptr<NudeNetRequest>>;
using OptionalHDRequest             = std::optional<std::shared_ptr<HDRequest>>;
using OptionalEDRequest             = std::optional<std::shared_ptr<EDRequest>>;

constexpr int HD_INPUT_SIZE = 640;

class GenericNudeNet;

struct ImageDetectionOutput {
    std::optional<std::vector<Detection>> features;
    std::optional<std::vector<Body>> bodies;
    std::optional<std::vector<Eye>> eyes;
};

class ImageDetector {
    public:
        virtual ~ImageDetector() = default;
        explicit ImageDetector(
            GenericNudeNet * nudenet,
            BlockingQueue<OptionalNudeNetRequest> * nudenetQueue,
            BlockingQueue<OptionalHDRequest> * hdQueue,
            BlockingQueue<OptionalEDRequest> * edQueue
        ): _nudenet(nudenet), _nudenetQueue(nudenetQueue), _hdQueue(hdQueue), _edQueue(edQueue) {}

        virtual bool analyze(std::shared_ptr<Job> &job, ImageDetectionOutput &detection) = 0;

    protected:
        void detectEyes(std::shared_ptr<Job>& job, ImageDetectionOutput &detection) const;

        GenericNudeNet * _nudenet;
        BlockingQueue<OptionalNudeNetRequest> * _nudenetQueue{};
        BlockingQueue<OptionalHDRequest> * _hdQueue{};
        BlockingQueue<OptionalEDRequest> * _edQueue{};
};


bool requiresBodySegmentation(const std::vector<Detection>& features, std::map<std::string, CensorBox>& featuresToCensor);

#endif //CENSORCORE_DETECTION_H
