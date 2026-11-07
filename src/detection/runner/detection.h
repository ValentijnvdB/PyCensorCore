#ifndef CENSORCORE_DETECTION_H
#define CENSORCORE_DETECTION_H

#include <future>
#include <map>
#include <memory>

#include "../detection_types.h"

#include "../../config/general_config.h"
#include "../../inference/inference_worker.h"
#include "../../types/job.h"

constexpr int HD_INPUT_SIZE = 640;

struct ImageDetectionOutput {
    std::optional<std::vector<Detection>> features;
    std::optional<std::vector<Body>> bodies;
    std::optional<std::vector<Eye>> eyes;
};

/** The inference workers a detector submits to. Owned by the ImagePipeline. */
struct DetectionWorkers {
    InferenceWorker* nudenet = nullptr;
    InferenceWorker* hd      = nullptr;
    InferenceWorker* ed      = nullptr;
};

class ImageDetector {
public:
    ImageDetector(const CoreConfig& config, const DetectionWorkers& workers)
        : _config(config), _workers(workers) {}
    virtual ~ImageDetector() = default;

    virtual bool analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) = 0;

protected:
    /** A model request in flight: the future plus the input shape needed to post-process it. */
    struct Pending {
        std::future<InferenceResult> future;
        std::vector<int64_t>         shape;
    };

    Pending submitFeatures(const Job& job) const;
    bool    collectFeatures(Job& job, ImageDetectionOutput& detection, Pending& pending) const;

    Pending submitBodies(const Job& job) const;
    bool    collectBodies(Job& job, ImageDetectionOutput& detection, Pending& pending) const;

    void detectEyes(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) const;

    const CoreConfig& _config;
    DetectionWorkers  _workers;
};

/** Whether a censor config needs body segmentation. */
enum class BodySegNeed {
    No,                 // never (or body_seg_override: false)
    IfFeaturesNeedIt,   // only if a detected feature has intersect_human
    Yes,                // always (FULL_BODY, or body_seg_override: true)
};
BodySegNeed bodySegNeed(const CensorConfig& config);

/** True if the config censors any eye label, i.e. eye detection is worth running. */
bool wantsEyes(const CensorConfig& config);

bool requiresBodySegmentation(const std::vector<Detection>& features, const std::map<std::string, CensorBox>& featuresToCensor);

#endif //CENSORCORE_DETECTION_H
