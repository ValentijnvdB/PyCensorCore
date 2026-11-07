#ifndef CENSORCORE_DETECTION_H
#define CENSORCORE_DETECTION_H

#include <future>
#include <map>
#include <memory>

#include "../detection_types.h"

#include "../../config/general_config.h"
#include "../../inference/inference_worker.h"
#include "../../models/yolo/yolo_runner.h"
#include "../../types/job.h"

struct ImageDetectionOutput {
    std::optional<std::vector<Detection>> features;
    std::optional<std::vector<Body>> bodies;
    std::optional<std::vector<Eye>> eyes;
};

/** The models a detector uses. Owned by the ImagePipeline. */
struct DetectionModels {
    YoloRunner*      features = nullptr;  // e.g. NudeNet
    YoloRunner*      bodies   = nullptr;  // person segmentation
    InferenceWorker* eyes     = nullptr;  // PFLD landmarks
};

class ImageDetector {
public:
    ImageDetector(const CoreConfig& config, const DetectionModels& models)
        : _config(config), _models(models) {}
    virtual ~ImageDetector() = default;

    virtual bool analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) = 0;

protected:
    using Pending = YoloRunner::Pending;

    Pending submitFeatures(const Job& job) const;
    bool    collectFeatures(Job& job, ImageDetectionOutput& detection, Pending& pending) const;

    Pending submitBodies(const Job& job) const;
    bool    collectBodies(Job& job, ImageDetectionOutput& detection, Pending& pending) const;

    void detectEyes(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) const;

    const CoreConfig& _config;
    DetectionModels   _models;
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
