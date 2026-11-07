#include "inference_worker.h"

#include <exception>

InferenceWorker::InferenceWorker(std::unique_ptr<OnnxSession> session)
    : _session(std::move(session)) {}

InferenceWorker::~InferenceWorker() {
    stop();
}

void InferenceWorker::start() {
    if (_thread.joinable()) return;
    _thread = std::thread(&InferenceWorker::loop, this);
}

void InferenceWorker::stop() {
    if (!_thread.joinable()) return;
    _queue.push(std::nullopt);  // sentinel
    _thread.join();
}

std::future<InferenceResult> InferenceWorker::submit(std::vector<InferenceInput> inputs) {
    auto request = std::make_shared<Request>();
    request->inputs = std::move(inputs);
    auto future = request->reply.get_future();
    _queue.push(std::move(request));
    return future;
}

void InferenceWorker::loop() {
    while (true) {
        auto item = _queue.pop();
        if (!item.has_value()) break;  // sentinel

        auto& request = *item;
        InferenceResult result;
        try {
            result.outputs.reserve(request->inputs.size());
            for (auto& input : request->inputs)
                result.outputs.push_back(_session->run(input.data, input.shape));
        } catch (const std::exception& e) {
            result.outputs.clear();
            result.error = "[" + _session->name() + "] " + e.what();
        }
        request->reply.set_value(std::move(result));
    }
}
