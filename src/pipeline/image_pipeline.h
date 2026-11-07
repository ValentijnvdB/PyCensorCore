#pragma once

#include <atomic>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>

#include "../cache_utils.h"
#include "../config/pipeline_config.h"
#include "../detection/detection_types.h"
#include "../detection/model_graph.h"
#include "../types/blocking_queue.h"
#include "../types/job.h"

struct WriteTask {
    std::variant<cv::Mat, CacheEntries>          data;
    std::filesystem::path                        output_path;
};

class ImagePipeline {
public:
    /**
     * Loads all models immediately (throws if a model cannot be loaded).
     * @param config       the models to load (see pipeline.yml)
     * @param max_workers  number of CPU worker threads
     * @param mode         's' (one model at a time; clip_to-only models only when needed)
     *                     or 'p' (independent models in parallel)
     */
    explicit ImagePipeline(const PipelineConfig& config, int max_workers = 4, char mode = 's');
    virtual ~ImagePipeline();

    void start();
    void stop();

    std::future<std::shared_ptr<Job>> submit(std::shared_ptr<Job> job);
    std::vector<std::shared_ptr<Job>> processBatch(std::vector<std::shared_ptr<Job>> jobs);

    [[nodiscard]] bool is_running() const { return _running.load(); }
    [[nodiscard]] const ModelGraph& graph() const { return *_graph; }

protected:
    void processOne(std::shared_ptr<Job>& job);

    BlockingQueue<std::optional<WriteTask>> _write_queue;

private:
    void cpuWorker();
    void write_worker();

    int _max_workers;
    std::atomic<bool> _running{false};

    std::unique_ptr<ModelGraph> _graph;

    static constexpr int WRITE_WORKERS = 3;

    using JobEntry = std::pair<std::shared_ptr<Job>, std::promise<std::shared_ptr<Job>>>;

    BlockingQueue<std::optional<JobEntry>> _job_queue;

    std::vector<std::thread> _cpu_workers;
    std::vector<std::thread> _write_workers;
};
