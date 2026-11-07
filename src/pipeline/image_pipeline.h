#pragma once

#include <atomic>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>

#include "../config/general_config.h"
#include "../detection/detection_types.h"
#include "../detection/runner/detection.h"
#include "../inference/inference_worker.h"
#include "../models/yolo/yolo_runner.h"
#include "../types/blocking_queue.h"
#include "../types/job.h"

struct WriteTask {
    std::variant<cv::Mat, ImageDetectionOutput>  data;
    std::filesystem::path                        output_path;
};

class ImagePipeline {
public:
    /**
     * Loads all models immediately (throws if a model cannot be loaded).
     * @param config       model paths, devices and thresholds
     * @param max_workers  number of CPU worker threads
     * @param mode         's' (sequential: body-seg only when needed) or 'p' (parallel)
     */
    explicit ImagePipeline(CoreConfig config, int max_workers = 4, char mode = 's');
    virtual ~ImagePipeline();

    void start();
    void stop();

    std::future<std::shared_ptr<Job>> submit(std::shared_ptr<Job> job);
    std::vector<std::shared_ptr<Job>> processBatch(std::vector<std::shared_ptr<Job>> jobs);

    [[nodiscard]] bool is_running() const { return _running.load(); }
    [[nodiscard]] const CoreConfig& config() const { return _config; }

protected:
    void processOne(std::shared_ptr<Job>& job);

    BlockingQueue<std::optional<WriteTask>> _write_queue;

private:
    void cpuWorker();
    void write_worker();

    CoreConfig _config;
    int _max_workers;
    std::atomic<bool> _running{false};

    std::unique_ptr<YoloRunner>      _features_model;
    std::unique_ptr<YoloRunner>      _bodies_model;
    std::unique_ptr<InferenceWorker> _ed_worker;
    std::unique_ptr<ImageDetector>   _runner;

    static constexpr int WRITE_WORKERS = 3;

    using JobEntry = std::pair<std::shared_ptr<Job>, std::promise<std::shared_ptr<Job>>>;

    BlockingQueue<std::optional<JobEntry>> _job_queue;

    std::vector<std::thread> _cpu_workers;
    std::vector<std::thread> _write_workers;
};
