#include "sequential.h"

#include "../../models/nudenet/generic.h"
#include "../../models/yolo.h"
#include "../../models/human_detection/hd_postprocess.h"


// ---------------------------------------------------------------------------
// SequentialAnalyzer::analyze
// ---------------------------------------------------------------------------

bool SequentialAnalyzer::analyze(std::shared_ptr<Job>& job, ImageDetectionOutput& detection) {
    if (job->cancelled.load()) return false;

    const bool need_features = !detection.features.has_value();
    const bool need_bodies   = !detection.bodies.has_value();
    const bool need_eyes     = !detection.eyes.has_value();

    // -------------------------------------- NudeNet --------------------------------------
    if (need_features) {
        std::vector<int64_t> nudenetShape;
        std::vector<float>   nudenetPrepped;
        _nudenet->prepareImage(job->image, job->size, nudenetPrepped, nudenetShape);

        auto nudenetRequest = std::make_shared<NudeNetRequest>(NudeNetRequest{
            .preppedImage = std::move(nudenetPrepped),
            .modelShape   = nudenetShape,
        });
        auto nudenetFuture = nudenetRequest->reply.get_future();
        _nudenetQueue->push(nudenetRequest);

        NudeNetResult nudenetResult = nudenetFuture.get();
        if (nudenetResult.error.has_value() || !nudenetResult.featuresRawOutput.has_value()) {
            job->success = false;
            job->error   = nudenetResult.error.value_or("NudeNet resulted in an unknown error.");
            return false;
        }

        detection.features = _nudenet->postprocess(
            nudenetResult.featuresRawOutput.value(),
            job->image.size(),
            nudenetShape,
            job->timestamp,
            job->config);
    }

    // -------------------------------------- Human Detection --------------------------------------
    if (((need_bodies && requiresBodySegmentation(detection.features.value(), job->config.features_to_censor))
        || (job->config.has_body_seg_override && job->config.body_seg_override))
        && !(job->config.has_body_seg_override && !job->config.body_seg_override))
    {
        const std::vector<int64_t> hdShape = {1, 3, HD_INPUT_SIZE, HD_INPUT_SIZE};

        auto hdPrepped  = prepareImageForYolo(job->image, hdShape);
        auto hdRequest  = std::make_shared<HDRequest>(HDRequest{
            .preppedImage = std::move(hdPrepped),
            .modelShape   = hdShape,
        });
        auto hdFuture = hdRequest->reply.get_future();
        _hdQueue->push(hdRequest);

        HDResult hdResult = hdFuture.get();
        if (hdResult.error.has_value() || !hdResult.hdRawOutput.has_value()) {
            job->success = false;
            job->error   = hdResult.error.value_or("Human Detection resulted in an unknown error.");
            return false;
        }

        detection.bodies = postprocessHD(
            hdResult.hdRawOutput.value(),
            job->image.size(),
            hdShape);
    }

    //  Eye detection
    if (need_eyes) detectEyes(job, detection);

    return true;
}