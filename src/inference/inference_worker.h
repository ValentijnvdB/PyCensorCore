#ifndef CENSORCORE_INFERENCE_WORKER_H
#define CENSORCORE_INFERENCE_WORKER_H

#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "onnx_session.h"
#include "../types/blocking_queue.h"

/** One input tensor for a model. */
struct InferenceInput {
    std::vector<float>   data;
    std::vector<int64_t> shape;
};

/** Outputs for every input of one request, in order, or an error. */
struct InferenceResult {
    std::vector<DetectorOutput> outputs;
    std::optional<std::string>  error;
};

/**
 * Runs one model on a dedicated thread.
 *
 * CPU workers submit requests (a batch of inputs, e.g. all face crops of one
 * image) and wait on the returned future. Serialising inference per model on
 * one thread keeps GPU memory use predictable.
 */
class InferenceWorker {
public:
    explicit InferenceWorker(std::unique_ptr<OnnxSession> session);
    ~InferenceWorker();

    InferenceWorker(const InferenceWorker&)            = delete;
    InferenceWorker& operator=(const InferenceWorker&) = delete;

    void start();
    void stop();

    /** Queue a request. Never throws for model errors; they are reported in the result. */
    std::future<InferenceResult> submit(std::vector<InferenceInput> inputs);

    [[nodiscard]] const OnnxSession& session() const { return *_session; }

private:
    struct Request {
        std::vector<InferenceInput>     inputs;
        std::promise<InferenceResult>   reply;
    };

    void loop();

    std::unique_ptr<OnnxSession>                                _session;
    BlockingQueue<std::optional<std::shared_ptr<Request>>>      _queue;
    std::thread                                                 _thread;
};

#endif // CENSORCORE_INFERENCE_WORKER_H
