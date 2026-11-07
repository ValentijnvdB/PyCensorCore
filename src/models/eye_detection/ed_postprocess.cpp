#include "ed_postprocess.h"

#include <algorithm>
#include <iostream>
#include <limits>

static constexpr int LEFT_EYE_START  = 36;
static constexpr int LEFT_EYE_END    = 41;
static constexpr int RIGHT_EYE_START = 42;
static constexpr int RIGHT_EYE_END   = 47;

static constexpr int EXPECTED_LANDMARKS = 68;
static constexpr int EXPECTED_VALUES    = EXPECTED_LANDMARKS * 2; // 136

// Fraction of faceRect dimensions used for the canonical two-eye box.
// Tune these to taste.
static constexpr float EYE_BOX_W_FRACTION = 0.80f;
static constexpr float EYE_BOX_H_FRACTION = 0.18f;

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

namespace {

// Computes a padded [x1, y1, x2, y2] bounding box from a subset of landmark
// points, remapped from normalized face-crop space to original image space.
// Returns std::nullopt if the cluster is degenerate (zero area after clamping).
std::optional<std::array<float, 4>> clusterToBox(
    const float*    landmarks,
    int             idxStart,
    int             idxEnd,
    const cv::Rect& faceRect,
    float           xPadding,
    float           yPadding)
{
    float minX = std::numeric_limits<float>::max();
    float minY = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float maxY = std::numeric_limits<float>::lowest();

    for (int i = idxStart; i <= idxEnd; ++i) {
        const float nx = landmarks[i * 2];
        const float ny = landmarks[i * 2 + 1];
        minX = std::min(minX, nx);
        minY = std::min(minY, ny);
        maxX = std::max(maxX, nx);
        maxY = std::max(maxY, ny);
    }

    const float pw = (maxX - minX) * xPadding;
    const float ph = (maxY - minY) * yPadding;
    minX -= pw;  minY -= ph;
    maxX += pw;  maxY += ph;

    minX = std::clamp(minX, 0.f, 1.f);
    minY = std::clamp(minY, 0.f, 1.f);
    maxX = std::clamp(maxX, 0.f, 1.f);
    maxY = std::clamp(maxY, 0.f, 1.f);

    if (maxX <= minX || maxY <= minY)
        return std::nullopt;

    return std::array<float, 4>{
        faceRect.x + minX * faceRect.width,
        faceRect.y + minY * faceRect.height,
        faceRect.x + maxX * faceRect.width,
        faceRect.y + maxY * faceRect.height
    };
}

// Computes the vertical centroid of a landmark cluster in image space.
float clusterCenterY(const float* landmarks, int idxStart, int idxEnd, const cv::Rect& faceRect)
{
    float sumY = 0.f;
    const int count = idxEnd - idxStart + 1;
    for (int i = idxStart; i <= idxEnd; ++i)
        sumY += landmarks[i * 2 + 1];
    const float normCy = sumY / count;
    return faceRect.y + normCy * faceRect.height;
}

// Computes the horizontal centroid of a landmark cluster in image space.
float clusterCenterX(const float* landmarks, int idxStart, int idxEnd, const cv::Rect& faceRect)
{
    float sumX = 0.f;
    const int count = idxEnd - idxStart + 1;
    for (int i = idxStart; i <= idxEnd; ++i)
        sumX += landmarks[i * 2];
    const float normCx = sumX / count;
    return faceRect.x + normCx * faceRect.width;
}

} // namespace

// ---------------------------------------------------------------------------
// postprocessED
// ---------------------------------------------------------------------------

Eye postprocessED(
    const DetectorOutput& raw,
    const cv::Rect&       faceRect,
    const std::string&    label,
    const float           score,
    float                 wFraction,
    float                 hFraction)
{
    // -------------------------------- Validate --------------------------------
    if (raw.tensors.empty() || raw.shapes.empty()) {
        std::cerr << "[EDPostprocess] Empty output tensors.\n";
        return {};
    }
    const auto& tensor = raw.tensors[0];
    if (tensor.size() < EXPECTED_VALUES) {
        std::cerr << "[EDPostprocess] Unexpected tensor size: "
                  << tensor.size() << " (expected " << EXPECTED_VALUES << ").\n";
        return {};
    }
    if (faceRect.empty()) {
        std::cerr << "[EDPostprocess] Degenerate faceRect, skipping.\n";
        return {};
    }

    const float* landmarks = tensor.data();

    // -------------------------------- Detect valid eye clusters --------------------------------
    // xPadding/yPadding passed as 0 here — sizing is handled by wFraction/hFraction.
    const auto leftBox  = clusterToBox(landmarks, LEFT_EYE_START,  LEFT_EYE_END,  faceRect, 0.f, 0.f);
    const auto rightBox = clusterToBox(landmarks, RIGHT_EYE_START, RIGHT_EYE_END, faceRect, 0.f, 0.f);

    const int detectedEyes = (leftBox ? 1 : 0) + (rightBox ? 1 : 0);

    Eye result;
    result.label = label;
    result.score = score;

    if (detectedEyes == 0) {
        // Empty eyeShape, caller can decide what to do.
        return result;
    }

    if (detectedEyes == 1) {
        // Fall back to the raw cluster box for whichever eye was found.
        const auto& box = leftBox ? *leftBox : *rightBox;
        result.eyeShape = {
            cv::Point(static_cast<int>(box[0]), static_cast<int>(box[1])),  // top-left
            cv::Point(static_cast<int>(box[2]), static_cast<int>(box[1])),  // top-right
            cv::Point(static_cast<int>(box[2]), static_cast<int>(box[3])),  // bottom-right
            cv::Point(static_cast<int>(box[0]), static_cast<int>(box[3])),  // bottom-left
        };
        return result;
    }

    // -------------------------------- Two eyes: build tilted parallelogram --------------------------------
    // Width spans the full canonical fraction of the face, centered on the
    // midpoint between both eye centroids.
    // Height is a canonical fraction of the face, but split per-eye so the
    // top and bottom edges can tilt independently with head rotation.

    const float leftCx  = clusterCenterX(landmarks, LEFT_EYE_START,  LEFT_EYE_END,  faceRect);
    const float rightCx = clusterCenterX(landmarks, RIGHT_EYE_START, RIGHT_EYE_END, faceRect);
    const float leftCy  = clusterCenterY(landmarks, LEFT_EYE_START,  LEFT_EYE_END,  faceRect);
    const float rightCy = clusterCenterY(landmarks, RIGHT_EYE_START, RIGHT_EYE_END, faceRect);

    const float halfW = (faceRect.width  * wFraction) / 2.f;
    const float halfH = (faceRect.height * hFraction) / 2.f;

    // Horizontal extents are symmetric around the face center.
    const float faceCx = faceRect.x + faceRect.width / 2.f;
    const float x1 = std::max(static_cast<float>(faceRect.x),                  faceCx - halfW);
    const float x2 = std::min(static_cast<float>(faceRect.x + faceRect.width), faceCx + halfW);

    // Vertical extents are per-eye, preserving tilt.
    const float leftY1  = std::max(static_cast<float>(faceRect.y),                   leftCy  - halfH);
    const float leftY2  = std::min(static_cast<float>(faceRect.y + faceRect.height), leftCy  + halfH);
    const float rightY1 = std::max(static_cast<float>(faceRect.y),                   rightCy - halfH);
    const float rightY2 = std::min(static_cast<float>(faceRect.y + faceRect.height), rightCy + halfH);

    // Clockwise: top-left → top-right → bottom-right → bottom-left
    result.eyeShape = {
        cv::Point(static_cast<int>(x1), static_cast<int>(leftY1)),   // top-left
        cv::Point(static_cast<int>(x2), static_cast<int>(rightY1)),  // top-right
        cv::Point(static_cast<int>(x2), static_cast<int>(rightY2)),  // bottom-right
        cv::Point(static_cast<int>(x1), static_cast<int>(leftY2)),   // bottom-left
    };

    return result;
}