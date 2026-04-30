#include "eye_detection.h"

#include <iostream>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include "../../config/general_config.h"



FaceCrop preprocessFaceCrop(const cv::Mat& faceCrop, const cv::Rect& faceRect) {
    cv::Mat blob;
    // blobFromImage handles resize, BGR→RGB, HWC→CHW, and [0,1] scaling in one call.
    cv::dnn::blobFromImage(
        faceCrop,
        blob,
        1.0 / 255.0,          // scale to [0, 1]
        cv::Size(112, 112),    // resize
        cv::Scalar(),          // no mean subtraction
        true,                  // swapRB: BGR → RGB
        false                  // no crop
    );

    // blob is CV_32F with shape [1, 3, 112, 112] — copy into a flat vector.
    const size_t count = blob.total();
    std::vector<float> inputData(
        reinterpret_cast<float*>(blob.data),
        reinterpret_cast<float*>(blob.data) + count);

    return FaceCrop{
        .inputData  = std::move(inputData),
        .inputShape = {1, 3, 112, 112},
        .faceRect   = faceRect,
    };
}


// --------------------------- INTERFERENCE ---------------------------

static Ort::Env gEnvED(ORT_LOGGING_LEVEL_WARNING, "detector_ed");

DetectorOutput runDetectorED(
    std::vector<float>&         inputData,
    const std::vector<int64_t>& inputShape)
{
    static Ort::Session session = []() {
        const std::string modelPath = "./models/pfld.onnx";

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = AppConfig::instance().flags().ed_cuda_device_id;

        if (AppConfig::instance().flags().ed_gpu_enabled) {
            try {
                opts.AppendExecutionProvider_CUDA(cudaOpts);
                std::cout << "[EDDetector] Using CUDA" << std::endl;
            } catch (const Ort::Exception&) {
                std::cout << "[EDDetector] CUDA unavailable, falling back to CPU." << std::endl;
            }
        } else {
            std::cout << "[EDDetector] Using CPU." << std::endl;
        }

        return Ort::Session(gEnvED, modelPath.c_str(), opts);
    }();

    Ort::AllocatorWithDefaultOptions allocator;

    auto inputNamePtr = session.GetInputNameAllocated(0, allocator);
    const char* inputName = inputNamePtr.get();

    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    const Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        inputData.data(), inputData.size(),
        inputShape.data(), inputShape.size());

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

    auto outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        &inputName, &inputTensor, 1,
        outputNames.data(), numOutputs);

    DetectorOutput result;
    result.tensors.resize(numOutputs);
    result.shapes.resize(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        auto   info  = outputTensors[i].GetTensorTypeAndShapeInfo();
        auto   shape = info.GetShape();
        size_t count = info.GetElementCount();

        const float* data = outputTensors[i].GetTensorData<float>();
        result.tensors[i].assign(data, data + count);
        result.shapes[i] = std::move(shape);
    }

    return result;
}
