#include "parallel.h"

#include "../../models/yolo.h"
#include "../../models/nudenet/nudenet.h"
#include "../../models/human_detection/hd_postprocess.h"

/**
 * Post processes NudeNet output.
 * Returns whether NudeNet and post process were successful
 * @param job
 * @param detection
 * @param nudenetResult
 * @param nudenetShape
 * @param nudenet
 * @return whether NudeNet and post process were successful
 */
bool postProcessNudenet(const std::shared_ptr<Job> &job, ImageDetectionOutput &detection, NudeNetResult nudenetResult, const std::vector<int64_t> &nudenetShape, GenericNudeNet *nudenet) {
    if (nudenetResult.error.has_value() || !nudenetResult.featuresRawOutput.has_value()) {
        job->success = false;
        job->error   = nudenetResult.error.has_value() ? nudenetResult.error  : "NudeNet resulted in an unknown error.";
        return false;
    }

    // detection was a success
    detection.features = nudenet->postprocess(
        nudenetResult.featuresRawOutput.value(),
        job->image.size(),
        nudenetShape,
        job->timestamp,
        job->config);

    return true;
}


bool postProcessHD(const std::shared_ptr<Job> &job, ImageDetectionOutput &detection, HDResult hdResult, const std::vector<int64_t> &hdShape) {
    if (hdResult.error.has_value() || !hdResult.hdRawOutput.has_value()) {
        job->success = false;
        job->error   = hdResult.error.has_value() ? hdResult.error : "Human Detection resulted in an unknown error.";
        return false;
    }

    // detection was a success
    detection.bodies = postprocessHD(
        hdResult.hdRawOutput.value(),
        job->image.size(),
        hdShape);

    return true;
}


bool ParallelAnalyzer::analyze(std::shared_ptr<Job> &job, ImageDetectionOutput &detection) {
    if (job->cancelled.load()) return false;

    std::future<NudeNetResult> nudenetFuture;
    std::future<HDResult> hdFuture;

    const bool need_features = !detection.features.has_value();
    // only run body segmentation if (bodies is empty OR override is true) AND override is not false
    const bool need_bodies = (!detection.bodies.has_value() || (job->config.has_body_seg_override && job->config.body_seg_override) )
                                 && !(job->config.has_body_seg_override && !job->config.body_seg_override);
    const bool need_eyes = !detection.eyes.has_value();

    // -------------------------------------- NudeNet GPU request --------------------------------------
    std::vector<int64_t> nudenetShape;
    if (need_features) {
        std::vector<float> nudenetPrepped;
        _nudenet->prepareImage(job->image, job->size, nudenetPrepped, nudenetShape);

        auto nudenetRequest = std::make_shared<NudeNetRequest>(NudeNetRequest{
            .preppedImage = std::move(nudenetPrepped),
            .modelShape = nudenetShape
        });
        nudenetFuture = nudenetRequest->reply.get_future();

        _nudenetQueue->push(nudenetRequest);
    }

    // ----------------------- HD tensor + GPU request (only when bodies are needed) -----------------------
    const std::vector<int64_t> hdShape = {1, 3, HD_INPUT_SIZE, HD_INPUT_SIZE};
    if (need_bodies) {
        auto hdPrepped = prepareImageForYolo(job->image, hdShape);

        auto hdRequest = std::make_shared<HDRequest>(HDRequest{
            .preppedImage = std::move(hdPrepped),
            .modelShape   = hdShape,
        });
        hdFuture      = hdRequest->reply.get_future();

        _hdQueue->push(hdRequest);
    }

    // Wait for results
    if (need_features) {
        NudeNetResult nudenetResult = nudenetFuture.get();
        auto success = postProcessNudenet(job, detection, nudenetResult, nudenetShape, _nudenet);
        if (!success) {
            job->success = false;
            job->error   = job->error.value_or("Unknown error during post processing of nudenet result!");
            return false;
        }
        //  Eye detection
        // Can't do this before, because it depends on the faces found by NudeNet.
        if (need_eyes) detectEyes(job, detection);
    }

    if (need_bodies) {
        HDResult hdResult = hdFuture.get();
        auto success = postProcessHD(job, detection, hdResult, hdShape);
        if (!success) {
            job->success = false;
            job->error   = job->error.value_or("Unknown error during post processing of hd result!");
            return false;
        }
    }

    return true;
}