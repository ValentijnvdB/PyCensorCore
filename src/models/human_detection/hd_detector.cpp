#include "hd_detector.h"

#include <iostream>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "../../config/general_config.h"

// One Env per logical detector — consistent with the v2/v3 pattern.
static Ort::Env gEnvHD(ORT_LOGGING_LEVEL_WARNING, "detector_hd");

DetectorOutput runDetectorHD(
    std::vector<float>&         inputData,
    const std::vector<int64_t>& inputShape)
{
    // Session is created once on first call.
    static Ort::Session session = []() {
        const std::string modelPath =
            AppConfig::instance().flags().hd_model;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = AppConfig::instance().flags().hd_cuda_device_id;

        if (AppConfig::instance().flags().hd_gpu_enabled) {
            try {
                opts.AppendExecutionProvider_CUDA(cudaOpts);
                std::cout << "[HDDetector] Using CUDA" << std::endl;
            } catch (const Ort::Exception&) {
                std::cout << "[HDDetector] CUDA unavailable, falling back to CPU."
                          << std::endl;
            }
        } else {
            std::cout << "[HDDetector] Using CPU." << std::endl;
        }

        return Ort::Session(gEnvHD, modelPath.c_str(), opts);
    }();

    // -------------------------------- Input --------------------------------
    Ort::AllocatorWithDefaultOptions allocator;

    auto inputNamePtr  = session.GetInputNameAllocated(0, allocator);
    const char* inputName = inputNamePtr.get();

    auto memInfo = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    const Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        inputData.data(), inputData.size(),
        inputShape.data(), inputShape.size());

    // -------------------------------- Output node names --------------------------------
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

    // -------------------------------- Inference --------------------------------
    auto outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        &inputName, &inputTensor, static_cast<size_t>(1),
        outputNames.data(), numOutputs);

    // -------------------------------- Pack raw results --------------------------------
    DetectorOutput result;
    result.tensors.resize(numOutputs);
    result.shapes.resize(numOutputs);

    for (size_t i = 0; i < numOutputs; ++i) {
        auto   info  = outputTensors[i].GetTensorTypeAndShapeInfo();
        auto   shape = info.GetShape();
        size_t count = info.GetElementCount();

        const auto* data = outputTensors[i].GetTensorData<float>();
        result.tensors[i].assign(data, data + count);
        result.shapes[i] = std::move(shape);
    }

    return result;
}
