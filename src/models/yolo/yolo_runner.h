#ifndef CENSORCORE_YOLO_RUNNER_H
#define CENSORCORE_YOLO_RUNNER_H

#include <future>
#include <memory>
#include <string>

#include "yolo_model.h"

/**
 * A YOLO model together with the worker thread that runs it.
 *
 *   auto pending = runner.submit(image, size);   // cheap, returns immediately
 *   auto dets    = runner.collect(pending);      // waits; throws on inference errors
 */
class YoloRunner {
public:
    YoloRunner(std::string name, const std::string& modelPath, const Device& device, YoloOptions options);

    void start() { _worker.start(); }
    void stop()  { _worker.stop(); }

    struct Pending {
        std::future<InferenceResult> future;
        InputTransform               transform;
    };

    [[nodiscard]] Pending submit(const cv::Mat& image, int requestedSize);
    [[nodiscard]] std::vector<Detection> collect(Pending& pending) const;

    /** submit + collect. */
    [[nodiscard]] std::vector<Detection> detect(const cv::Mat& image, int requestedSize);

    [[nodiscard]] const YoloModel&   model() const { return _model; }
    [[nodiscard]] const std::string& name()  const { return _worker.session().name(); }

private:
    InferenceWorker _worker;
    YoloModel       _model;
};

#endif // CENSORCORE_YOLO_RUNNER_H
