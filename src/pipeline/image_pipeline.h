// pipeline.h
#pragma once

#include <atomic>
#include <filesystem>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "../types/blocking_queue.h"
#include "../types/job.h"
#include "../detection/runner/detection.h"

#include "../detection/detection_types.h"

#include "../models/nudenet/generic.h"

using OptionalJob                   = std::optional<std::shared_ptr<Job>>;
using OptionalNudeNetRequest        = std::optional<std::shared_ptr<NudeNetRequest>>;
using OptionalHDRequest             = std::optional<std::shared_ptr<HDRequest>>;
using OptionalEDRequest             = std::optional<std::shared_ptr<EDRequest>>;

struct WriteTask {
    std::variant<cv::Mat, ImageDetectionOutput>  data;
    std::filesystem::path                   output_path;
};

class ImagePipeline {
public:
    explicit ImagePipeline(int max_workers);
    explicit ImagePipeline(int max_workers, int nnVersion);
    explicit ImagePipeline(int max_workers, char mode);
    explicit ImagePipeline(int max_workers, int nnVersion, char mode);
    virtual ~ImagePipeline();

    void start();
    void stop();

    std::future<std::shared_ptr<Job>> submit(std::shared_ptr<Job> job);
    std::vector<std::shared_ptr<Job>> processBatch(std::vector<std::shared_ptr<Job>> jobs);

    bool is_running() const { return _running.load(); }

protected:
    void processOne(std::shared_ptr<Job>& job);

    // Subclasses push pre-encoded write tasks here; the writer thread drains it.
    BlockingQueue<std::optional<WriteTask>> _write_queue;

    // NudeNet queue
    std::shared_ptr<BlockingQueue<OptionalNudeNetRequest>> _nudenet_queue;
    // Human Detection queue
    std::shared_ptr<BlockingQueue<OptionalHDRequest>>      _hd_queue;
    // Eye Detection queue
    std::shared_ptr<BlockingQueue<OptionalEDRequest>>      _ed_queue;

    // Both overridden by ImagePipeline.
    void nudenet_worker() const;
    void hd_worker() const;
    void ed_worker() const;

private:
    void cpuWorker();
    void write_worker();

    int _max_workers;
    std::atomic<bool> _running{false};

    std::unique_ptr<GenericNudeNet> _nudenet = nullptr;
    std::unique_ptr<ImageDetector>  _runner = nullptr;

    static constexpr int WRITE_WORKERS = 3;

    using JobEntry = std::pair<std::shared_ptr<Job>, std::promise<std::shared_ptr<Job>>>;

    BlockingQueue<std::optional<JobEntry>> _job_queue;

    std::vector<std::thread> _cpu_workers;
    std::vector<std::thread> _write_workers;
    std::thread _nudenet_thread;
    std::thread _hd_thread;
    std::thread _ed_thread;
};
