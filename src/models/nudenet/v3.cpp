#include "v3.h"

#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <opencv2/dnn.hpp>

#include "../../config/general_config.h"
#include "../yolo.h"
#include "labels.h"


static Ort::Env gEnv(ORT_LOGGING_LEVEL_WARNING, "detector_v3");

// ---------------------------------------------------------------------------
// prepareImage — NCHW layout, [0,1] normalized, RGB channel order
//
// The v3 model (YOLOv8 exported to ONNX) uses PyTorch's channel-first
// convention, so the input shape is {1, 3, H, W}.
//
// This delegates to the existing prepareImageForYolo utility so that any
// future changes to that function (letterboxing, mean subtraction, etc.)
// are automatically picked up here.
// ---------------------------------------------------------------------------

void NudeNetV3::prepareImage(
    const cv::Mat&        image,
    const int             targetSize,
    std::vector<float>&   outData,
    std::vector<int64_t>& outShape)
{
    // --------------------------- Compute target dimensions ---------------------------
    int w, h;
    if (targetSize > 0) {
        if (image.cols > image.rows) {
            const float scale = static_cast<float>(image.cols) / static_cast<float>(targetSize);
            w = targetSize;
            h = static_cast<int>(static_cast<float>(image.rows) / scale);
        } else {
            const float scale = static_cast<float>(image.rows) / static_cast<float>(targetSize);
            w = static_cast<int>(static_cast<float>(image.cols) / scale);
            h = targetSize;
        }
    } else {
        w = image.cols;
        h = image.rows;
    }

    // Round up to nearest multiple of 32.
    if (w % 32 != 0) w = ((w + 31) / 32) * 32;
    if (h % 32 != 0) h = ((h + 31) / 32) * 32;

    outShape = {1, 3, h, w};
    outData  = prepareImageForYolo(image, outShape);
}

// ---------------------------------------------------------------------------
// runInference
// ---------------------------------------------------------------------------

DetectorOutput NudeNetV3::runInference(
    std::vector<float>&         inputData,
    const std::vector<int64_t>& inputShape)
{
        // --------------------------- Session (created once via static) ---------------------------
    static Ort::Session session = []() {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

        // Try CUDA first, fall back to CPU automatically
        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = AppConfig::instance().flags().nn_cuda_device_id;
        if (AppConfig::instance().flags().nudenet_gpu_enabled) {
            try {
                opts.AppendExecutionProvider_CUDA(cudaOpts);
                std::cout << "[NudeNetV3] Using CUDA" << std::endl;
            } catch (const Ort::Exception&) {
                std::cout << "[NudeNetV3] CUDA unavailable, falling back to CPU." << std::endl;
            }
        } else {
            std::cout << "[NudeNetV3] Using CPU." << std::endl;
        }

        return Ort::Session(gEnv, AppConfig::instance().flags().nudenet_path.c_str(), opts);
    }();

    // --------------------------- Inspect model I/O ---------------------------
    Ort::AllocatorWithDefaultOptions allocator;

    // Input
    auto inputNamePtr  = session.GetInputNameAllocated(0, allocator);
    const char* inputName = inputNamePtr.get();

    // --------------------------- Build input tensor ---------------------------
    auto memInfo = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtArenaAllocator, OrtMemTypeDefault);

    const Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        inputData.data(), inputData.size(),
        inputShape.data(), inputShape.size());

    // -------------------------------- Collect output node names ---------------------------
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

    // --------------------------- Run inference ---------------------------
    auto outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        &inputName,   &inputTensor, (size_t)1,
        outputNames.data(), numOutputs);

    // --------------------------- Pack results ---------------------------
    DetectorOutput result;
    result.tensors.resize(numOutputs);
    result.shapes.resize(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        auto info  = outputTensors[i].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        size_t count = info.GetElementCount();

        const float* data = outputTensors[i].GetTensorData<float>();
        result.tensors[i].assign(data, data + count);
        result.shapes[i] = shape;
    }

    return result;
}

// ---------------------------------------------------------------------------
// postprocess
//
// modelShape is forwarded to postprocessV3 so it can rescale box coordinates
// from the model's input resolution back to original-image space.
// ---------------------------------------------------------------------------

std::vector<Detection> NudeNetV3::postprocess(
    const DetectorOutput&       output,
    const cv::Size&             originalSize,
    const std::vector<int64_t>& modelShape,
    double                      timestamp,
    const CensorConfig&         config)
{
        if (output.tensors.empty()) return {};

    const auto& data = output.tensors[0];
    const auto& shape = output.shapes[0];

    const int numAttributes = static_cast<int>(shape[1]);
    const int numAnchors    = static_cast<int>(shape[2]);

    const float scaleX = static_cast<float>(originalSize.width)  / modelShape[3];
    const float scaleY = static_cast<float>(originalSize.height) / modelShape[2];

    // We need these temporary vectors for OpenCV's NMSBoxes function
    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    const auto minConf = AppConfig::instance().flags().nudenet_min_confidence;

    for (int i = 0; i < numAnchors; ++i) {
        float maxScore = 0;
        int classIdx = -1;

        for (int c = 0; c < 18; ++c) {
            const float score = data[(4 + c) * numAnchors + i];
            if (score > maxScore) {
                maxScore = score;
                classIdx = c;
            }
        }
        if (maxScore < minConf) continue;

        const float cx = data[0 * numAnchors + i];
        const float cy = data[1 * numAnchors + i];
        const float w  = data[2 * numAnchors + i];
        const float h  = data[3 * numAnchors + i];

        // Convert center-based to top-left based for cv::Rect
        int x = static_cast<int>((cx - 0.5f * w) * scaleX);
        int y = static_cast<int>((cy - 0.5f * h) * scaleY);
        int width = static_cast<int>(w * scaleX);
        int height = static_cast<int>(h * scaleY);

        classIds.push_back(classIdx);
        confidences.push_back(maxScore);
        boxes.emplace_back(x, y, width, height);
    }

    // --- Non-Maximum Suppression ---
    constexpr float nmsThreshold = 0.75f; // Adjust this: lower = stricter (fewer boxes)
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, 0, nmsThreshold, indices);

    // Features to censor shortcut
    auto featuresToCensor = config.features_to_censor;

    std::vector<Detection> results;
    for (const int idx : indices) {
        // filter
        const std::string& label = V3_LABELS[classIds[idx]];
        // if (featuresToCensor.find(label) == featuresToCensor.end()) continue;
        // const float minProb = featuresToCensor[label].min_probability;

        // We need to censor this feature, so create object and add to result
        Detection det;
        det.label = label;
        det.score = confidences[idx];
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