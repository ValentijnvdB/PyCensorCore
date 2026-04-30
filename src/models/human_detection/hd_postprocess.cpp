#include "hd_postprocess.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "../../config/general_config.h"

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<cv::Point> chaikin(const std::vector<cv::Point>& points, int iterations = 2) {
if (points.size() < 3) return points;

std::vector<cv::Point> result = points;

for (int i = 0; i < iterations; ++i) {
    std::vector<cv::Point> next;
    const int n = result.size();
    next.reserve(n * 2);

    for (int j = 0; j < n; ++j) {
        const cv::Point& p0 = result[j];
        const cv::Point& p1 = result[(j + 1) % n];

        next.emplace_back( (3 * p0.x + p1.x) / 4, (3 * p0.y + p1.y) / 4 );
        next.emplace_back( (p0.x + 3 * p1.x) / 4, (p0.y + 3 * p1.y) / 4 );
    }

    result = std::move(next);
}

return result;
}

} // namespace

// ---------------------------------------------------------------------------
// postprocessHD
// ---------------------------------------------------------------------------

std::vector<Body> postprocessHD(
    const DetectorOutput&       raw,
    const cv::Size&             origSize,
    const std::vector<int64_t>& inputShape)
{
    // -------------------------------- Validate tensors --------------------------------
    // YOLO26-seg produces exactly 2 output tensors.
    if (raw.tensors.size() < 2 || raw.shapes.size() < 2)
        return {};

    // output0: [1, max_det, 4 + num_classes + num_protos]
    const auto& shape0 = raw.shapes[0];
    if (shape0.size() < 3) return {};

    // output1: [1, num_protos, proto_h, proto_w]
    const auto& shape1 = raw.shapes[1];
    if (shape1.size() < 4) return {};

    const int maxDet    = static_cast<int>(shape0[1]);
    const int rowStride = static_cast<int>(shape0[2]); // 4 + 1 + 1 + num_protos

    const int numProtos = static_cast<int>(shape1[1]);
    const int protoH    = static_cast<int>(shape1[2]);
    const int protoW    = static_cast<int>(shape1[3]);

    // End2end layout: [x1, y1, x2, y2, conf, class_id, coeff0..coeffN]
    constexpr int kConfOffset  = 4;
    constexpr int kCoeffOffset = 6; // class_id occupies index 5
    if (rowStride != kCoeffOffset + numProtos) return {};

    // Model input spatial dimensions (e.g. 640 x 640).
    const auto modelW = static_cast<float>(inputShape[3]);
    const auto modelH = static_cast<float>(inputShape[2]);

    // -------------------------------- Iterate over detections --------------------------------
    // output0 layout: [batch=0, det_idx, channel]
    // Flattened row-major: data[det * rowStride + channel]
    const float* data0    = raw.tensors[0].data();
    const float* protoData = raw.tensors[1].data();

    std::vector<Body> result;
    result.reserve(maxDet);

    const auto minConf = AppConfig::instance().flags().hd_min_confidence;
    for (int d = 0; d < maxDet; ++d) {
        const float* row = data0 + d * rowStride;

        // -------------------------------- Bounding box (xyxy, model-input coords) --------------------------------
        float bx1 = std::clamp(row[0], 0.f, modelW);
        float by1 = std::clamp(row[1], 0.f, modelH);
        float bx2 = std::clamp(row[2], 0.f, modelW);
        float by2 = std::clamp(row[3], 0.f, modelH);

        if (bx2 <= bx1 || by2 <= by1)
            continue; // degenerate / padding detection

        // -------------------------------- Confidence --------------------------------
        const float conf = row[kConfOffset];

        // test against global min confidence requirement
        if (conf < minConf) continue;

        // Skip zero-confidence padding slots (unused slots from the fixed
        // 300-slot output have conf == 0; use a small epsilon to be safe).
        if (conf <= 0.f) continue;

        // -------------------------------- Mask coefficients (start at index 6) --------------------------------
        const float* coeffs = row + kCoeffOffset;

        // -------------------------------- Map bbox to proto-mask space for cropping --------------------------------
        int px1 = static_cast<int>(std::floor(bx1 / modelW * protoW));
        int py1 = static_cast<int>(std::floor(by1 / modelH * protoH));
        int px2 = static_cast<int>(std::ceil (bx2 / modelW * protoW));
        int py2 = static_cast<int>(std::ceil (by2 / modelH * protoH));
        px1 = std::clamp(px1, 0, protoW - 1);
        py1 = std::clamp(py1, 0, protoH - 1);
        px2 = std::clamp(px2, 0, protoW);
        py2 = std::clamp(py2, 0, protoH);

        // -------------------------------- Compute mask = sigmoid(coeffs · protos) --------------------------------
        cv::Mat mask(protoH, protoW, CV_32FC1, 0.f);

        for (int p = 0; p < numProtos; ++p) {
            float coeff = coeffs[p];
            if (std::abs(coeff) < 1e-5f) continue;

            const float* protoPlane = protoData + p * protoH * protoW;
            auto*       maskPtr    = reinterpret_cast<float*>(mask.data);

            for (int i = 0; i < protoH * protoW; ++i)
                maskPtr[i] += coeff * protoPlane[i];
        }
        // Sigmoid + threshold within bbox crop → binary mask
        cv::Mat cropMask = cv::Mat::zeros(protoH, protoW, CV_8UC1);
        for (int y = py1; y < py2; ++y) {
            const float* src = mask.ptr<float>(y);
            auto*     dst = cropMask.ptr<uint8_t>(y);
            for (int x = px1; x < px2; ++x)
                dst[x] = (sigmoid(src[x]) >= 0.5f) ? 255 : 0;
        }

        // -------------------------------- Resize binary mask to original image resolution --------------------------------
        cv::Mat fullMask;
        cv::resize(cropMask, fullMask, origSize, 0, 0, cv::INTER_NEAREST);

        // -------------------------------- Find outermost contour --------------------------------
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(fullMask, contours,
                         cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (contours.empty()) continue;

        // Pick the largest contour by area (the body outline).
        auto& best = *std::max_element(
            contours.begin(), contours.end(),
            [](const auto& a, const auto& b){
                return cv::contourArea(a) < cv::contourArea(b);
            });

        if (!best.empty()) {
            std::vector<cv::Point> output;
            cv::approxPolyDP(best, output, 5.0, /*closed=*/true);
            output = chaikin(output, 2);
            result.push_back(Body{
                .bodyShape = std::move(output),
                .score     = conf,
            });
        }
    }

    return result;
}