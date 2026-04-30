#include "detection.h"

#include <iostream>

#include "../../models/eye_detection/eye_detection.h"
#include "../../models/eye_detection/ed_postprocess.h"


bool requiresBodySegmentation(const std::vector<Detection>& features, std::map<std::string, CensorBox>& featuresToCensor) {
    for (const auto& f: features) {
        if (auto label = f.label; featuresToCensor[label].intersect_human) {
            return true;
        }
    }
    return false;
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

// Collects FaceCrops from a set of face detections for a given eye label.
// faceRects is populated in parallel so ed output can be remapped to image space.
static void collectFaceCrops(
    const std::shared_ptr<Job>&   job,
    const std::vector<Detection>& faces,
    const std::string&            eyeLabel,
    std::vector<FaceCrop>&        cropsOut,
    std::vector<std::string>&     labelsOut)
{
    for (const auto& f : faces) {
        cv::Rect rect = boxToRect(f.box);
        if (rect.empty()) continue;

        cropsOut.push_back(preprocessFaceCrop(job->image(rect), rect));
        labelsOut.push_back(eyeLabel);
    }
}

void ImageDetector::detectEyes(std::shared_ptr<Job>& job, ImageDetectionOutput &detection) const {
    std::vector<Detection> f_faces, m_faces;
    for (const auto& f : detection.features.value()) {
        if (f.label == "FACE_FEMALE") f_faces.push_back(f);
        if (f.label == "FACE_MALE")   m_faces.push_back(f);
    }

    std::vector<FaceCrop>   croppedFaces;
    std::vector<std::string> labels;

    collectFaceCrops(job, f_faces, "EYES_FEMALE", croppedFaces, labels);
    collectFaceCrops(job, m_faces, "EYES_MALE",   croppedFaces, labels);

    std::vector<Eye> result;
    if (!croppedFaces.empty()) {
        auto edRequest = std::make_shared<EDRequest>(EDRequest{
            .faceCrops = std::move(croppedFaces),
        });
        auto edFuture = edRequest->reply.get_future();
        _edQueue->push(edRequest);

        EDResult edResult = edFuture.get();
        if (edResult.error.has_value()) {
            std::cerr << "[" << job->job_id << "] Eye detection failed: "
                      << edResult.error.value() << "\n";
            // Non-fatal: continue without eye detections.
        } else {
            for (size_t i = 0; i < edResult.perFaceRawOutputs.size(); ++i) {
                auto eyeBoxes = postprocessED(
                    edResult.perFaceRawOutputs[i],
                    edRequest->faceCrops[i].faceRect, labels[i]);  // rect is self-contained in FaceCrop
                result.push_back(eyeBoxes);
            }
        }
    }
    detection.eyes = result;
}
