#include "detection.h"

#include <iostream>

#include "../../models/eye_detection/eye_detection.h"
#include "../../models/eye_detection/ed_postprocess.h"
#include "../../models/human_detection/hd_postprocess.h"
#include "../../models/nudenet/v3.h"
#include "../../models/yolo.h"


bool requiresBodySegmentation(const std::vector<Detection>& features, const std::map<std::string, CensorBox>& featuresToCensor) {
    // find(), not operator[]: operator[] inserted every detected label into the
    // job's config with a zero-initialized CensorBox (min_probability 0).
    for (const auto& f: features) {
        if (const auto it = featuresToCensor.find(f.label); it != featuresToCensor.end() && it->second.intersect_human)
            return true;
    }
    return false;
}

BodySegNeed bodySegNeed(const CensorConfig& config) {
    if (config.has_body_seg_override)
        return config.body_seg_override ? BodySegNeed::Yes : BodySegNeed::No;
    if (config.features_to_censor.count("FULL_BODY"))
        return BodySegNeed::Yes;
    if (config.requires_body_seg)
        return BodySegNeed::IfFeaturesNeedIt;
    return BodySegNeed::No;
}

static const char* const EYE_LABELS[] = {"EYES_FEMALE", "EYES_MALE"};

bool wantsEyes(const CensorConfig& config) {
    for (const auto* label : EYE_LABELS)
        if (config.features_to_censor.count(label)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/** Waits for a request; on error marks the job failed and returns nullopt. */
static std::optional<DetectorOutput> awaitSingle(Job& job, std::future<InferenceResult>& future) {
    InferenceResult result = future.get();
    if (result.error.has_value() || result.outputs.size() != 1) {
        job.success = false;
        job.error   = result.error.value_or("inference returned no output");
        return std::nullopt;
    }
    return std::move(result.outputs.front());
}

// ---------------------------------------------------------------------------
// Features (NudeNet)
// ---------------------------------------------------------------------------

ImageDetector::Pending ImageDetector::submitFeatures(const Job& job) const {
    InferenceInput input;
    nudenet_v3::prepareImage(job.image, job.size, input.data, input.shape);
    auto shape = input.shape;

    std::vector<InferenceInput> inputs;
    inputs.push_back(std::move(input));
    return {_workers.nudenet->submit(std::move(inputs)), std::move(shape)};
}

bool ImageDetector::collectFeatures(Job& job, ImageDetectionOutput& detection, Pending& pending) const {
    auto output = awaitSingle(job, pending.future);
    if (!output) return false;
    detection.features = nudenet_v3::postprocess(
        *output, job.image.size(), pending.shape, _config.nudenet_min_confidence);
    return true;
}

// ---------------------------------------------------------------------------
// Bodies (human segmentation)
// ---------------------------------------------------------------------------

ImageDetector::Pending ImageDetector::submitBodies(const Job& job) const {
    std::vector<int64_t> shape = {1, 3, HD_INPUT_SIZE, HD_INPUT_SIZE};
    std::vector<InferenceInput> inputs;
    inputs.push_back({prepareImageForYolo(job.image, shape), shape});
    return {_workers.hd->submit(std::move(inputs)), std::move(shape)};
}

bool ImageDetector::collectBodies(Job& job, ImageDetectionOutput& detection, Pending& pending) const {
    auto output = awaitSingle(job, pending.future);
    if (!output) return false;
    detection.bodies = postprocessHD(*output, job.image.size(), pending.shape, _config.hd_min_confidence);
    return true;
}

// ---------------------------------------------------------------------------
// Eye Detection
// ---------------------------------------------------------------------------

static cv::Rect boxToRect(const std::array<float, 4>& box) {
    const int x = static_cast<int>(box[0]);
    const int y = static_cast<int>(box[1]);
    const int w = static_cast<int>(box[2]);
    const int h = static_cast<int>(box[3]);
    return {x, y, w, h};
}

// Faces below this score are not worth running the landmark model on; the
// eyes inherit the face score and are filtered by min_probability later.
// Kept independent of the censor config so cached eyes stay valid.
static constexpr float EYE_MIN_FACE_SCORE = 0.05f;

// Collects FaceCrops from a set of face detections for a given eye label.
static void collectFaceCrops(
    const std::shared_ptr<Job>&   job,
    const std::vector<Detection>& faces,
    const std::string&            eyeLabel,
    std::vector<FaceCrop>&        cropsOut,
    std::vector<std::string>&     labelsOut,
    std::vector<float>&           scoresOut)
{
    const cv::Rect imageRect({0, 0}, job->image.size());
    for (const auto& f : faces) {
        if (f.score < EYE_MIN_FACE_SCORE) continue;
        const cv::Rect rect = boxToRect(f.box) & imageRect;
        if (rect.empty()) continue;

        cropsOut.push_back(preprocessFaceCrop(job->image(rect), rect));
        labelsOut.push_back(eyeLabel);
        scoresOut.push_back(f.score);
    }
}

void ImageDetector::detectEyes(std::shared_ptr<Job>& job, ImageDetectionOutput &detection) const {
    std::vector<Detection> f_faces, m_faces;
    for (const auto& f : detection.features.value()) {
        if (f.label == "FACE_FEMALE") f_faces.push_back(f);
        if (f.label == "FACE_MALE")   m_faces.push_back(f);
    }

    std::vector<FaceCrop>    croppedFaces;
    std::vector<std::string> labels;
    std::vector<float>       scores;

    collectFaceCrops(job, f_faces, "EYES_FEMALE", croppedFaces, labels, scores);
    collectFaceCrops(job, m_faces, "EYES_MALE",   croppedFaces, labels, scores);

    std::vector<Eye> result;
    if (!croppedFaces.empty()) {
        std::vector<InferenceInput> inputs;
        inputs.reserve(croppedFaces.size());
        for (auto& crop : croppedFaces)
            inputs.push_back({std::move(crop.inputData), crop.inputShape});

        InferenceResult edResult = _workers.ed->submit(std::move(inputs)).get();
        if (edResult.error.has_value()) {
            std::cerr << "[" << job->job_id << "] Eye detection failed: "
                      << edResult.error.value() << "\n";
            // Non-fatal: continue without eye detections.
        } else {
            for (size_t i = 0; i < edResult.outputs.size(); ++i) {
                result.push_back(postprocessED(edResult.outputs[i], croppedFaces[i].faceRect, labels[i], scores[i]));
            }
        }
    }
    detection.eyes = result;
}
