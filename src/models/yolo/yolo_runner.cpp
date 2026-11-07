#include "yolo_runner.h"

#include <stdexcept>

YoloRunner::YoloRunner(std::string name, const std::string& modelPath, const Device& device, YoloOptions options)
    : _worker(std::make_unique<OnnxSession>(modelPath, device, std::move(name))),
      _model(_worker.session(), std::move(options)) {}

YoloRunner::Pending YoloRunner::submit(const cv::Mat& image, const int requestedSize) {
    auto prepared = _model.prepare(image, requestedSize);
    std::vector<InferenceInput> inputs;
    inputs.push_back(std::move(prepared.input));
    return {_worker.submit(std::move(inputs)), prepared.transform};
}

std::vector<Detection> YoloRunner::collect(Pending& pending) const {
    InferenceResult result = pending.future.get();
    if (result.error.has_value())
        throw std::runtime_error(*result.error);
    if (result.outputs.size() != 1)
        throw std::runtime_error("[" + name() + "] inference returned no output");
    return _model.decode(result.outputs.front(), pending.transform);
}

std::vector<Detection> YoloRunner::detect(const cv::Mat& image, const int requestedSize) {
    auto pending = submit(image, requestedSize);
    return collect(pending);
}
