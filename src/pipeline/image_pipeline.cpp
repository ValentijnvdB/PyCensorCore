#include "image_pipeline.h"

#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

#include "pipeline_utils.h"

#include "../models/nudenet/v2.h"
#include "../models/nudenet/v3.h"
#include "../models/human_detection/hd_detector.h"
#include "../models/eye_detection/eye_detection.h"

#include "../draw/draw.h"
#include "../censor.h"
#include "../cache_utils.h"

#include "../config/general_config.h"

#include "../box/box.h"

#include "../detection/runner/parallel.h"
#include "../detection/runner/sequential.h"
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

ImagePipeline::ImagePipeline(const int max_workers, const int nnVersion, const char mode)
    : _nudenet_queue(std::make_shared<BlockingQueue<OptionalNudeNetRequest>>()),
      _hd_queue(std::make_shared<BlockingQueue<OptionalHDRequest>>()),
      _ed_queue(std::make_shared<BlockingQueue<OptionalEDRequest>>()),
      _max_workers(max_workers)
{
    if (!(nnVersion == 2 || nnVersion == 3)) {
        std::cerr << "WARNING: NudeNet version must be 2 or 3! Was " << nnVersion << ". Falling back to v3." << std::endl;
    }

    if (nnVersion == 2) {
        _nudenet = std::make_unique<NudeNetV2>();
    } else {
        _nudenet = std::make_unique<NudeNetV3>();
    }

    if (!(mode == 's' or mode == 'p')) {
        std::cerr << "WARNING: mode should be s or p. Was" << mode << ". Falling back to 's'." << std::endl;
    }

    if (mode == 'p') {
        _runner = std::make_unique<ParallelAnalyzer>(_nudenet.get(), _nudenet_queue.get(), _hd_queue.get(), _ed_queue.get());
    } else {
        _runner = std::make_unique<SequentialAnalyzer>(_nudenet.get(), _nudenet_queue.get(), _hd_queue.get(), _ed_queue.get());
    }
}

ImagePipeline::ImagePipeline(const int max_workers, const char mode) : ImagePipeline(max_workers, 3, mode) {}
ImagePipeline::ImagePipeline(const int max_workers, const int nnVersion) : ImagePipeline(max_workers, nnVersion, 's') {}
ImagePipeline::ImagePipeline(const int max_workers) : ImagePipeline(max_workers, 3) {}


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

    _nudenet_thread = std::thread(&ImagePipeline::nudenet_worker, this);
    _hd_thread      = std::thread(&ImagePipeline::hd_worker,      this);
    _ed_thread      = std::thread(&ImagePipeline::ed_worker, this);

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

    // Sentinel for nudenet worker.
    _nudenet_queue->push(std::nullopt);
    if (_nudenet_thread.joinable()) _nudenet_thread.join();

    // Sentinel for hd worker.
    _hd_queue->push(std::nullopt);
    if (_hd_thread.joinable()) _hd_thread.join();

    // Sentinel for ed worker.
    _ed_queue->push(std::nullopt);
    if (_ed_thread.joinable()) _ed_thread.join();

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
// nudenet_worker — drains _nudenet_queue, runs NudeNet
// ---------------------------------------------------------------------------

void ImagePipeline::nudenet_worker() const {
    while (true) {
        auto item = _nudenet_queue->pop(std::chrono::milliseconds(QUEUE_TIMEOUT));
        if (!item.has_value())
            continue;  // timeout

        if (!item->has_value())
            break;  // sentinel

        const auto& data  = item->value();
        std::optional<DetectorOutput> modelOutput;
        std::optional<std::string>    error;

        try {
            modelOutput = _nudenet->runInference(data->preppedImage, data->modelShape);
        } catch (const std::exception& e) {
            error = e.what();
        }

        data->reply.set_value(NudeNetResult {
            .featuresRawOutput  = std::move(modelOutput),
            .error              = error
        });
    }
}

// ---------------------------------------------------------------------------
// hd_worker — drains _hd_gpu_queue, runs the body-seg model.
// ---------------------------------------------------------------------------

void ImagePipeline::hd_worker() const {
    while (true) {
        auto item = _hd_queue->pop(std::chrono::milliseconds(QUEUE_TIMEOUT));
        if (!item.has_value())
            continue;  // timeout

        if (!item->has_value())
            break;  // sentinel

        const auto& data = item->value();
        std::optional<DetectorOutput>  rawOutput;
        std::optional<std::string>  error;

        try {
            rawOutput = runDetectorHD(data->preppedImage, data->modelShape);
        } catch (const std::exception& e) {
            error = e.what();
        }

        data->reply.set_value(HDResult {
            .hdRawOutput    = std::move(rawOutput),
            .error          = error
        });
    }
}

// ---------------------------------------------------------------------------
// ed_worker — drains _ed_gpu_queue, runs the Eye Detection model.
// ---------------------------------------------------------------------------

void ImagePipeline::ed_worker() const {
    while (true) {
        auto item = _ed_queue->pop(std::chrono::milliseconds(QUEUE_TIMEOUT));
        if (!item.has_value())
            continue;  // timeout

        if (!item->has_value())
            break;  // sentinel

        const auto& data = item->value();
        std::vector<DetectorOutput> perFaceOutputs;
        std::optional<std::string>  error;

        try {
            perFaceOutputs.reserve(data->faceCrops.size());
            for (auto& crop : data->faceCrops) {
                perFaceOutputs.push_back(
                    runDetectorED(crop.inputData, crop.inputShape));
            }
        } catch (const std::exception& e) {
            error = e.what();
        }

        data->reply.set_value(EDResult{
            .perFaceRawOutputs = std::move(perFaceOutputs),
            .error             = error,
        });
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

        const auto&[data, output_path] = item->value();
        if (std::holds_alternative<cv::Mat>(data)) {
            if (auto image = std::get<cv::Mat>(data); !cv::imwrite(output_path.string(), image))
                std::cerr << "[writer] cv::imwrite failed: " << output_path << "\n";
        } else if (std::holds_alternative<ImageDetectionOutput>(data)) {
            auto d = std::get<ImageDetectionOutput>(data);
            writeImageCache(output_path, d);
        } else {
            std::cerr << "[writer] unknown type when writing to " << output_path << "\n";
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

    // --- Step 2: check the cache ---
    std::optional<std::filesystem::path> cache_file;
    if (job->useCache) {
        const auto cacheBaseDir = job->cacheBaseDir.value_or(
            std::filesystem::path("./cache/image"));
        cache_file = cacheBaseDir / hashImage(job->image);
    }

    ImageDetectionOutput detection;
    if (!job->overrideCache) {
        detection = readImageCache(cache_file);
    }

    if (job->cancelled.load()) return;

    // --- Step 3: Run detection models if required ---
    const bool need_features = !detection.features.has_value();
    const bool need_bodies   = !detection.bodies.has_value();
    const bool need_eyes     = !detection.eyes.has_value();

    if (need_features || need_bodies || need_eyes) {

        // run detection
        const auto success = _runner->analyze(job, detection);

        if (!success) {
            job->success = false;
            if (!job->error.has_value()) {
                job->error = "Detection failed for unknown reasons.";
            }
            return;
        }

        // write to cache
        if (job->useCache) {
            _write_queue.push(WriteTask{
                .data        = detection,
                .output_path = cache_file.value(),
            });
        }
    }

    // --- Step 4: early exit ---
    if (job->earlyExit) {
        job->result = ProcessedResult{
            .image       = job->image,
            .output_path = std::nullopt,
            .features    = detection.features.value_or(std::vector<Detection>{}),
            .bodies      = detection.bodies.value_or(std::vector<Body>{}),
            .eyes        = detection.eyes.value_or(std::vector<Eye>{}),
        };
        job->success = true;
        return;
    }

    // --- Step 5: Filter features & bodies not in the censoring config/below threshold ---
    auto features = filterFeatures(
        detection.features.value_or(std::vector<Detection>{}), job->config.features_to_censor);
    detection.features = features;

    auto bodies = filterBodies(
        detection.bodies.value_or(std::vector<Body>{}), job->config.body_conf_threshold);
    detection.bodies = bodies;

    if (job->cancelled.load()) return;

    // --- Step 6: process detections into boxes ---
    // At this point detection.features must be set,
    // otherwise something has gone wrong
    if (!detection.features.has_value()) {
        job->success = false;
        job->error   = "detection.features not set";
        return;
    }

    // convert features
    std::vector<Box> boxes;
    for (const auto& detected : detection.features.value()) {
        boxes.emplace_back(toBox(
            detected,
            detection.bodies.value(),
            job->timestamp,
            job->config));
    }

    // convert body to boxes if required
    if (job->config.features_to_censor.find("FULL_BODY") != job->config.features_to_censor.end()
        && detection.bodies.has_value()) {
        for (const auto &body : detection.bodies.value()) {
            boxes.push_back(convertBody(body, job->timestamp, job->config));
        }
    }

    // convert eyes
    for (const auto &eye: detection.eyes.value()) {
        if (job->config.features_to_censor.find(eye.label) == job->config.features_to_censor.end()) continue;
        boxes.emplace_back(convertEyes(eye, detection.bodies.value(), job->timestamp, job->config));
    }

    // --- Step 7: apply censor ---
    applyCensorBoxes(job->image, boxes, job->config);

    // --- Step 8: hand off to writer ---
    if (job->outputPath.has_value())
        _write_queue.push(WriteTask{
            .data        = job->image,
            .output_path = job->outputPath.value(),
        });

    // --- Step 9: return result ---
    job->result = ProcessedResult{
        .image       = std::move(job->image),
        .output_path = job->outputPath,
        .features    = detection.features.value_or(std::vector<Detection>{}),
        .bodies      = detection.bodies.value_or(std::vector<Body>{}),
        .eyes        = detection.eyes.value_or(std::vector<Eye>{}),
    };
    job->success = true;
}
