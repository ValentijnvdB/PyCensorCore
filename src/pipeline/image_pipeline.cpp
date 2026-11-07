#include "image_pipeline.h"

#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

#include <iomanip>
#include <sstream>

#include "../box/box.h"
#include "../cache_utils.h"
#include "../censor.h"
#include "../detection/process.h"


static constexpr auto QUEUE_TIMEOUT = std::chrono::milliseconds(1);

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Hash a image
 * @param image the image to hash
 * @return the image hash
 */
std::string hashImage(const cv::Mat& image) {
    const cv::Mat continuous = image.isContinuous() ? image : image.clone();
    const uint8_t* data = continuous.data;
    const size_t   size = continuous.total() * continuous.elemSize();

    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }

    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << hash;
    return oss.str();
}


// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

ImagePipeline::ImagePipeline(const PipelineConfig& config, const int max_workers, const char mode)
    : _max_workers(max_workers)
{
    if (mode != 's' && mode != 'p')
        std::cerr << "WARNING: mode should be 's' or 'p', got '" << mode << "'. Using 's'." << std::endl;
    _graph = std::make_unique<ModelGraph>(config, mode == 'p');
}


ImagePipeline::~ImagePipeline() {
    if (_running.load())
        stop();
}

void ImagePipeline::start() {
    if (_running.load())
        return;

    _running.store(true);

    for (int i = 0; i < _max_workers; ++i)
        _cpu_workers.emplace_back(&ImagePipeline::cpuWorker, this);

    _graph->start();

    for (int i = 0; i < WRITE_WORKERS; ++i)
        _write_workers.emplace_back(&ImagePipeline::write_worker, this);
}

void ImagePipeline::stop() {
    _running.store(false);

    // Sentinel for each CPU worker.
    for (int i = 0; i < _max_workers; ++i)
        _job_queue.push(std::nullopt);

    for (auto& t : _cpu_workers)
        if (t.joinable()) t.join();
    _cpu_workers.clear();

    _graph->stop();

    // Sentinel for each writer thread.
    for (int i = 0; i < WRITE_WORKERS; ++i)
        _write_queue.push(std::nullopt);

    for (auto& t : _write_workers)
        if (t.joinable()) t.join();
    _write_workers.clear();
}

// ---------------------------------------------------------------------------
// Submission
// ---------------------------------------------------------------------------

std::future<std::shared_ptr<Job>> ImagePipeline::submit(std::shared_ptr<Job> job) {
    if (!_running.load())
        throw std::runtime_error("Pipeline is not running. Call start() first.");

    std::promise<std::shared_ptr<Job>> promise;
    auto future = promise.get_future();
    _job_queue.push(JobEntry{std::move(job), std::move(promise)});
    return future;
}

std::vector<std::shared_ptr<Job>> ImagePipeline::processBatch(
    std::vector<std::shared_ptr<Job>> jobs)
{
    std::vector<std::future<std::shared_ptr<Job>>> futures;
    futures.reserve(jobs.size());
    for (auto& job : jobs)
        futures.push_back(submit(std::move(job)));

    std::vector<std::shared_ptr<Job>> results;
    results.reserve(futures.size());
    for (auto& f : futures)
        results.push_back(f.get());
    return results;
}

// ---------------------------------------------------------------------------
// CPU worker
// ---------------------------------------------------------------------------

void ImagePipeline::cpuWorker() {
    while (true) {
        auto item = _job_queue.pop(QUEUE_TIMEOUT);
        if (!item.has_value())
            continue;  // timeout

        if (!item->has_value())
            break;  // sentinel

        auto& [job, promise] = item->value();
        try {
            processOne(job);
        } catch (const std::exception& e) {
            job->success = false;
            job->error   = e.what();
        }
        promise.set_value(job);
    }
}

// ---------------------------------------------------------------------------
// Writer thread pool
// ---------------------------------------------------------------------------

void ImagePipeline::write_worker() {
    while (true) {
        auto item = _write_queue.pop(QUEUE_TIMEOUT);
        if (!item.has_value())
            continue;

        if (!item->has_value())
            break;

        // An exception escaping this thread would std::terminate the whole
        // process, so failures are logged instead.
        const auto&[data, output_path] = item->value();
        try {
            if (std::holds_alternative<cv::Mat>(data)) {
                if (!cv::imwrite(output_path.string(), std::get<cv::Mat>(data)))
                    std::cerr << "[writer] cv::imwrite failed: " << output_path << "\n";
            } else {
                writeImageCache(output_path, std::get<CacheEntries>(data));
            }
        } catch (const std::exception& e) {
            std::cerr << "[writer] failed to write " << output_path << ": " << e.what() << "\n";
        }
    }
}

// ---------------------------------------------------------------------------
// Process image function
// ---------------------------------------------------------------------------

void ImagePipeline::processOne(std::shared_ptr<Job>& job)
{
    // check if we should skip this job
    if (job->skipExisting &&
        job->outputPath.has_value() &&
        std::filesystem::exists(job->outputPath->string())) {
        job->success = true;
        job->skipped = true;
        return;
    }

    // --- Step 1: load image ---
    if (job->image.empty()) {
        if (!job->input_path.has_value()) {
            job->success = false;
            job->error   = "no image or input_path provided";
            return;
        }
        job->image = cv::imread(job->input_path->string());
        if (job->image.empty()) {
            job->success = false;
            job->error   = "cv::imread failed: " + job->input_path->string();
            return;
        }
    }

    const CensorConfig* config = job->config ? &*job->config : nullptr;
    if (config) _graph->validate(*config);

    // --- Step 2: check the cache ---
    std::optional<std::filesystem::path> cache_file;
    if (job->useCache && job->cacheBaseDir.has_value())
        cache_file = *job->cacheBaseDir / hashImage(job->image);

    const auto fingerprints = _graph->fingerprints(job->size);
    CacheEntries entries;
    if (!job->overrideCache) entries = readImageCache(cache_file);
    StageDetections detections = cachedDetections(entries, fingerprints);
    std::vector<std::string> cached;
    for (const auto& [stage, _] : detections) cached.push_back(stage);

    if (job->cancelled.load()) return;

    // --- Step 3: run the models whose results are missing ---
    const auto ran = _graph->run(*job, detections, _graph->plan(config), config);
    if (job->cancelled.load()) return;

    if (!ran.empty() && cache_file.has_value()) {
        updateCache(entries, detections, fingerprints);
        _write_queue.push(WriteTask{.data = std::move(entries), .output_path = *cache_file});
    }

    // --- Step 4: detection only ---
    if (job->earlyExit || !config) {
        job->result = ProcessedResult{
            .image       = job->image,
            .output_path = std::nullopt,
            .detections  = std::move(detections),
            .stage_order = _graph->stageNames(),
        .cached      = cached,
        };
        job->success = true;
        return;
    }

    // --- Step 5: censor ---
    std::vector<Box> boxes = buildBoxes(detections, _graph->stageNames(), job->timestamp, *config);
    applyCensorBoxes(job->image, boxes, *config);

    // --- Step 6: hand off to writer ---
    if (job->outputPath.has_value())
        _write_queue.push(WriteTask{
            .data        = job->image,
            .output_path = job->outputPath.value(),
        });

    // --- Step 7: return result ---
    job->result = ProcessedResult{
        .image       = std::move(job->image),
        .output_path = job->outputPath,
        .detections  = std::move(detections),
        .stage_order = _graph->stageNames(),
        .cached      = cached,
    };
    job->success = true;
}
