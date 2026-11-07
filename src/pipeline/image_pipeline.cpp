#include "image_pipeline.h"

#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

#include "pipeline_utils.h"


#include "../draw/draw.h"
#include "../censor.h"
#include "../cache_utils.h"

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

ImagePipeline::ImagePipeline(CoreConfig config, const int max_workers, const char mode)
    : _config(std::move(config)),
      _max_workers(max_workers)
{
    // Options reproduce the v1 NudeNet v3 / human-segmentation behaviour.
    YoloOptions features;
    features.resize         = ResizeMode::Rect;
    features.min_confidence = _config.nudenet_min_confidence;
    features.nms_iou        = 0.75f;
    features.agnostic_nms   = true;
    features.max_det        = 0;  // v1 had no limit
    _features_model = std::make_unique<YoloRunner>(
        "NudeNet", _config.nudenet_path, Device{_config.nudenet_gpu_enabled, _config.nn_cuda_device_id}, features);

    YoloOptions bodies;
    bodies.resize         = ResizeMode::Stretch;
    bodies.min_confidence = _config.hd_min_confidence;
    bodies.classes        = {0};  // COCO 'person'
    _bodies_model = std::make_unique<YoloRunner>(
        "HumanDetection", _config.hd_model, Device{_config.hd_gpu_enabled, _config.hd_cuda_device_id}, bodies);

    _ed_worker = std::make_unique<InferenceWorker>(std::make_unique<OnnxSession>(
        _config.ed_model, Device{_config.ed_gpu_enabled, _config.ed_cuda_device_id}, "EyeDetection"));

    const DetectionModels workers{_features_model.get(), _bodies_model.get(), _ed_worker.get()};

    if (!(mode == 's' or mode == 'p')) {
        std::cerr << "WARNING: mode should be s or p. Was" << mode << ". Falling back to 's'." << std::endl;
    }

    if (mode == 'p') {
        _runner = std::make_unique<ParallelAnalyzer>(_config, workers);
    } else {
        _runner = std::make_unique<SequentialAnalyzer>(_config, workers);
    }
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

    _features_model->start();
    _bodies_model->start();
    _ed_worker->start();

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

    _features_model->stop();
    _bodies_model->stop();
    _ed_worker->stop();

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
                writeImageCache(output_path, std::get<ImageDetectionOutput>(data), _config);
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

    // --- Step 2: check the cache ---
    std::optional<std::filesystem::path> cache_file;
    if (job->useCache && job->cacheBaseDir.has_value()) {
        cache_file = *job->cacheBaseDir / hashImage(job->image);
    }

    ImageDetectionOutput detection;
    if (!job->overrideCache) {
        detection = readImageCache(cache_file, _config);
    }

    if (job->cancelled.load()) return;

    // --- Step 3: Run detection models if required ---
    const bool need_features = !detection.features.has_value();
    const bool need_bodies   = !detection.bodies.has_value();
    const bool need_eyes     = !detection.eyes.has_value() && wantsEyes(job->config);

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
        if (cache_file.has_value()) {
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
    for (const auto &eye: filterEyes(detection.eyes.value_or(std::vector<Eye>{}), job->config.features_to_censor)) {
        if (eye.eyeShape.empty()) continue;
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
