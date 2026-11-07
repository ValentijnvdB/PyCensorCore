#include "onnx_session.h"

#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <thread>

#include <onnxruntime_cxx_api.h>

namespace {

// ORT recommends a single Env per process; it must outlive every session.
// Deliberately leaked: destroying it during static destruction, after the CUDA
// runtime has started tearing down, corrupts the heap and aborts the process.
Ort::Env& env() {
    static Ort::Env* instance = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "censor_core");
    return *instance;
}

} // namespace

int autoThreads(const int cpuSessions) {
    const int cores = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, cores / std::max(1, cpuSessions));
}

struct OnnxSession::Impl {
    Ort::Session              session{nullptr};
    std::string               inputName;
    std::vector<std::string>  outputNameStrs;
    std::vector<const char*>  outputNames;
};

OnnxSession::OnnxSession(const std::string& modelPath, const Device& device, std::string name)
    : _impl(std::make_unique<Impl>()), _name(std::move(name))
{
    // Create the Env before touching execution providers: ORT can't load provider
    // libraries (CUDA) without one, so the first session would silently fall back to CPU.
    Ort::Env& ortEnv = env();

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, device.threads));
    opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

    if (device.gpu) {
        OrtCUDAProviderOptions cudaOpts{};
        cudaOpts.device_id = device.cuda_device_id;
        try {
            opts.AppendExecutionProvider_CUDA(cudaOpts);
            std::cout << "[" << _name << "] Using CUDA device " << device.cuda_device_id << std::endl;
        } catch (const Ort::Exception& e) {
            std::cout << "[" << _name << "] CUDA unavailable, falling back to CPU: " << e.what() << std::endl;
        }
    } else {
        std::cout << "[" << _name << "] Using CPU, " << std::max(1, device.threads) << " thread(s)." << std::endl;
    }

    try {
        _impl->session = Ort::Session(ortEnv, modelPath.c_str(), opts);
    } catch (const Ort::Exception& e) {
        throw std::runtime_error("[" + _name + "] failed to load model '" + modelPath + "': " + e.what());
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto& session = _impl->session;

    _impl->inputName = session.GetInputNameAllocated(0, allocator).get();
    _inputShape      = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    const size_t numOutputs = session.GetOutputCount();
    _impl->outputNameStrs.reserve(numOutputs);
    for (size_t i = 0; i < numOutputs; ++i) {
        _impl->outputNameStrs.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
        _outputShapes.push_back(session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
    }
    for (const auto& s : _impl->outputNameStrs)
        _impl->outputNames.push_back(s.c_str());

    const Ort::ModelMetadata meta = session.GetModelMetadata();
    for (const auto& key : meta.GetCustomMetadataMapKeysAllocated(allocator)) {
        if (auto value = meta.LookupCustomMetadataMapAllocated(key.get(), allocator))
            _metadata[key.get()] = value.get();
    }
}

OnnxSession::~OnnxSession() = default;

DetectorOutput OnnxSession::run(std::vector<float>& input, const std::vector<int64_t>& shape) const {
    const auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, input.data(), input.size(), shape.data(), shape.size());

    const char* inputName = _impl->inputName.c_str();
    auto outputs = _impl->session.Run(
        Ort::RunOptions{nullptr},
        &inputName, &inputTensor, 1,
        _impl->outputNames.data(), _impl->outputNames.size());

    DetectorOutput result;
    result.tensors.resize(outputs.size());
    result.shapes.resize(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto info  = outputs[i].GetTensorTypeAndShapeInfo();
        const float* data = outputs[i].GetTensorData<float>();
        result.tensors[i].assign(data, data + info.GetElementCount());
        result.shapes[i] = info.GetShape();
    }
    return result;
}
