#include "v2.h"
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <opencv2/imgproc.hpp>

#include "../../config/general_config.h"
#include "labels.h"

static Ort::Env gEnvV2(ORT_LOGGING_LEVEL_WARNING, "detector_v2");

// ---------------------------------------------------------------------------
// prepareImage
//
// Matches the Python pipeline exactly:
//   1. Compute uniform scale so the longest side == targetSize.
//   2. Resize with that scale (both axes identically — no aspect distortion).
//   3. Zero-pad the bottom and right edges to make the canvas targetSize×targetSize.
//   4. Cast to float32 and subtract ImageNet BGR means: [103.939, 116.779, 123.68].
//   5. Store in NHWC layout {1, targetSize, targetSize, 3} — no channel reordering,
//      the model was trained on BGR-mean-subtracted data.
// ---------------------------------------------------------------------------

void NudeNetV2::prepareImage(
    const cv::Mat&        image,
    int                   targetSize,
    std::vector<float>&   outData,
    std::vector<int64_t>& outShape)
{
    // --------------------------- Step 1: compute uniform scale ---------------------------
    // Python: scale = utils.get_image_resize_scale(raw_img, size)
    // That helper returns min(size/h, size/w) so the longest side fits exactly.
    float scale = 1.0f;
    if (targetSize > 0) {
        const float scaleW = static_cast<float>(targetSize) / static_cast<float>(image.cols);
        const float scaleH = static_cast<float>(targetSize) / static_cast<float>(image.rows);
        scale = std::min(scaleW, scaleH);
    }

    // --------------------------- Step 2: uniform resize ---------------------------
    cv::Mat resized;
    if (scale != 1.0f)
        cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_LINEAR);
    else
        resized = image;  // no copy — just a reference

    // --------------------------- Step 3: zero-pad to targetSize×targetSize ---------------------------
    // Python: cv2.copyMakeBorder(adj_img, 0, size-h, 0, size-w, BORDER_CONSTANT, value=0)
    const int padH = (targetSize > 0) ? (targetSize - resized.rows) : 0;
    const int padW = (targetSize > 0) ? (targetSize - resized.cols) : 0;

    cv::Mat padded;
    if (padH > 0 || padW > 0)
        cv::copyMakeBorder(resized, padded, 0, padH, 0, padW,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    else
        padded = resized;

    const int H = padded.rows;
    const int W = padded.cols;

    // ---------------------- Steps 4 + 5: float32 cast, mean subtraction, NHWC flatten ----------------------
    // Python: adj_img = adj_img.astype(np.float32); adj_img -= [103.939, 116.779, 123.68]
    // OpenCV stores pixels as BGR, and the means are given in BGR order,
    // so no channel swap is needed.
    static constexpr float MEAN_B = 103.939f;
    static constexpr float MEAN_G = 116.779f;
    static constexpr float MEAN_R = 123.68f;

    outShape = {1, H, W, 3};
    outData.resize(H * W * 3);

    size_t idx = 0;
    for (int row = 0; row < H; ++row) {
        const uchar* rowPtr = padded.ptr<uchar>(row);
        for (int col = 0; col < W; ++col) {
            outData[idx++] = static_cast<float>(rowPtr[col * 3 + 0]) - MEAN_B; // B
            outData[idx++] = static_cast<float>(rowPtr[col * 3 + 1]) - MEAN_G; // G
            outData[idx++] = static_cast<float>(rowPtr[col * 3 + 2]) - MEAN_R; // R
        }
    }
}

// ---------------------------------------------------------------------------
// runInference
// ---------------------------------------------------------------------------

DetectorOutput NudeNetV2::runInference(
    std::vector<float>&         inputData,
    const std::vector<int64_t>& inputShape)
{
    // Created once; reused across every call.
    static Ort::Session session = []() {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = AppConfig::instance().flags().nn_cuda_device_id;
        if (AppConfig::instance().flags().nudenet_gpu_enabled) {
            try {
                opts.AppendExecutionProvider_CUDA(cudaOpts);
                std::cout << "[NudeNetV2] Using CUDA" << std::endl;
            } catch (const Ort::Exception&) {
                std::cout << "[NudeNetV2] CUDA unavailable, falling back to CPU." << std::endl;
            }
        } else {
            std::cout << "[NudeNetV2] Using CPU." << std::endl;
        }

        return Ort::Session(gEnvV2, "./models/detector_v2_default_checkpoint.onnx", opts);
    }();

    // --------------------------- Input ---------------------------
    Ort::AllocatorWithDefaultOptions allocator;

    auto inputNamePtr = session.GetInputNameAllocated(0, allocator);
    const char* inputName = inputNamePtr.get();

    auto memInfo = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    const Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        inputData.data(), inputData.size(),
        inputShape.data(), inputShape.size());

    // --------------------------- Output node names ---------------------------
    const size_t numOutputs = session.GetOutputCount();

    std::vector<std::string> outputNameStrs;
    std::vector<const char*> outputNames;
    outputNameStrs.reserve(numOutputs);
    outputNames.reserve(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        auto ptr = session.GetOutputNameAllocated(i, allocator);
        outputNameStrs.emplace_back(ptr.get());
        outputNames.push_back(outputNameStrs.back().c_str());
    }

    // --------------------------- Inference ---------------------------
    auto outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        &inputName,  &inputTensor, static_cast<size_t>(1),
        outputNames.data(), numOutputs);

    // --------------------------- Pack results ---------------------------
    DetectorOutput result;
    result.tensors.resize(numOutputs);
    result.shapes.resize(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        auto info  = outputTensors[i].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        size_t count = info.GetElementCount();

        const auto* data = outputTensors[i].GetTensorData<float>();
        result.tensors[i].assign(data, data + count);
        result.shapes[i] = shape;
    }

    return result;
}

// ---------------------------------------------------------------------------
// postprocess
//
// The model outputs boxes in the coordinate space of the (padded + scaled)
// image. Dividing by scale maps them back to original-image pixels, matching
// the Python pipeline's `box[i] / scale` step. scale travels job-locally via
// PreprocessedData → GPUResult to avoid any cross-thread state.
//
// modelShape is unused for v2.
// ---------------------------------------------------------------------------

std::vector<Detection> NudeNetV2::postprocess(
    const DetectorOutput&       output,
    const cv::Size&             originalSize,
    const std::vector<int64_t>& modelShape,
    const double                timestamp,
    const CensorConfig&         config)
{
       // Expect exactly 3 output tensors: boxes, scores, labels.
    if (output.tensors.size() < 3) return {};

    // --------------------------- Unpack tensors ---------------------------
    // Actual model output order (confirmed via debug): [boxes, labels, scores]
    // output0: boxes  — shape [1, 300, 4]
    // output1: labels — shape [1, 300], stored as float32, interpreted as int
    // output2: scores — shape [1, 300]
    const auto& boxData   = output.tensors[0];
    const auto& labelData = output.tensors[1];
    const auto& scoreData = output.tensors[2];

    // Number of raw detections is determined by the scores vector length.
    const int N = static_cast<int>(scoreData.size());
    if (N == 0) return {};

    // --------------------------- Build cv::Rect / score / classId vectors for NMS ---------------------------
    std::vector<cv::Rect> boxes;
    std::vector<float>    confidences;
    std::vector<int>      classIds;
    boxes.reserve(N);
    confidences.reserve(N);
    classIds.reserve(N);

    for (int i = 0; i < N; ++i) {
        const float score = scoreData[i];

        // Labels are stored as raw int32 bit patterns inside a float32 tensor.
        // static_cast would numerically convert (giving 0 for values in [0,1)),
        // so we reinterpret the bits directly instead.
        int classIdx;
        std::memcpy(&classIdx, &labelData[i], sizeof(int));
        if (classIdx < 0 || classIdx >= static_cast<int>(V2_LABELS.size())) continue;

        // Boxes are in the scaled+padded image space — divide by scale to get
        // back to original-image pixel coordinates.
        // Python: x1 = floor(box[0]/scale), x2 = ceil(box[2]/scale), etc.
        const float xScale = static_cast<float>(originalSize.width) / static_cast<float>(modelShape[2]);
        const float yScale = static_cast<float>(originalSize.height) / static_cast<float>(modelShape[1]);
        const float x1 = boxData[i * 4 + 0];
        const float y1 = boxData[i * 4 + 1];
        const float x2 = boxData[i * 4 + 2];
        const float y2 = boxData[i * 4 + 3];

        // Clip to image boundary.
        const int ix = std::max(0, static_cast<int>(std::floor(x1 * xScale)));
        const int iy = std::max(0, static_cast<int>(std::floor(y1 * yScale)));
        const int iw = std::min(static_cast<int>(std::ceil(x2 * xScale)), originalSize.width)  - ix;
        const int ih = std::min(static_cast<int>(std::ceil(y2 * yScale)), originalSize.height) - iy;

        if (iw <= 0 || ih <= 0) continue;

        boxes.emplace_back(ix, iy, iw, ih);
        confidences.push_back(score);
        classIds.push_back(classIdx);
    }

    if (boxes.empty()) return {};

    // --------------------------- NMS ---------------------------
    // The v2 model applies NMS internally, so a loose threshold is fine here;
    // this second pass just removes any residual near-duplicates.
    // constexpr float nmsThreshold = 0.5f;
    // std::vector<int> indices;
    // cv::dnn::NMSBoxes(boxes, confidences, 0.0f, nmsThreshold, indices);

    // --------------------------- Build result list ---------------------------
    std::vector<Detection> results;
    results.reserve(boxes.size());

    const auto minConf = AppConfig::instance().flags().nudenet_min_confidence;
    for (int idx = 0; idx < boxes.size(); ++idx) {
        const std::string& label = V2_LABELS[classIds[idx]];

        // // Skip labels that are not in the censoring config.
        // auto it = featuresToCensor.find(label);
        // if (it == featuresToCensor.end()) continue;
        //
        // // Apply per-label minimum probability threshold.
        if (confidences[idx] < minConf) continue;

        Detection det;
        det.label     = label;
        det.score     = confidences[idx];
        // Store as [x, y, w, h] to match the shared Detection format.
        det.box = {
            static_cast<float>(boxes[idx].x),
            static_cast<float>(boxes[idx].y),
            static_cast<float>(boxes[idx].width),
            static_cast<float>(boxes[idx].height)
        };
        results.push_back(std::move(det));
    }

    return results;
}