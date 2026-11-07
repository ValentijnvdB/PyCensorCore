#ifndef CENSORCORE_JOB_H
#define CENSORCORE_JOB_H

#include <atomic>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../detection/detection_types.h"
#include "../config/censor_config.h"

struct ProcessedResult {
    cv::Mat image;
    std::optional<std::filesystem::path> output_path;
    StageDetections detections;   // every stage that ran (or came from the cache)
    std::vector<std::string> stage_order;  // pipeline order of the stages
    std::vector<std::string> cached;       // stages whose results came from the cache
};

struct Job {
    // --- input (provide exactly one of image or input_path) ---
    std::string job_id;
    cv::Mat image;                                      // pre-loaded image
    std::optional<std::filesystem::path> input_path;   // or load from disk on the worker thread
    int size                                        = 0;  // input size for dynamic models; 0 = the model's own (imgsz)
    double timestamp                                = 0.0;
    std::optional<std::filesystem::path> outputPath;
    std::optional<std::filesystem::path> cacheBaseDir;
    std::optional<CensorConfig> config;                // none: run every model, return detections only

    // --- control flags ---
    bool earlyExit                                 = false;
    bool overrideCache                             = false;
    bool skipExisting                              = false;
    bool useCache                                  = true;
    std::atomic<bool> cancelled{false};

    // --- set by pipeline ---
    bool success                                    = false;
    bool skipped                                    = false;
    std::optional<std::string> error;
    std::optional<ProcessedResult> result;
};

#endif
