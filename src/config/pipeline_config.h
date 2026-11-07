#ifndef CENSORCORE_PIPELINE_CONFIG_H
#define CENSORCORE_PIPELINE_CONFIG_H

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../inference/onnx_session.h"
#include "../models/yolo/yolo_model.h"

/** One YOLO model in the pipeline. */
struct ModelSpec {
    std::string              name;
    std::string              path;
    Device                   device;
    YoloOptions              options;        // includes classes, labels and label_prefix
    std::vector<std::string> run_on;         // cascade: run on crops of these labels (empty = whole image)
    float                    crop_padding = 0.1f;  // grow each crop by this fraction of its size
};

/** The facial-landmark (eye) stage. */
struct LandmarkSpec {
    std::string                        path;
    Device                             device;
    std::map<std::string, std::string> run_on;          // face label -> eye label
    float                              min_face_score = 0.05f;
};

/** Which models a pipeline loads. Read from pipeline.yml. */
struct PipelineConfig {
    std::vector<ModelSpec>      models;
    std::optional<LandmarkSpec> landmarks;
};

/** Name of the landmark stage in results and caches. */
inline constexpr const char* LANDMARKS_STAGE = "landmarks";

/**
 * Parses a pipeline config. Relative model paths are resolved against baseDir
 * (the folder of the YAML file, or the working directory for Python dicts).
 */
PipelineConfig pipelineConfigFromJson(const nlohmann::json& root, const std::filesystem::path& baseDir);

/** Loads a pipeline config from a .yml/.yaml/.json file. */
PipelineConfig loadPipelineConfig(const std::string& path);

/** Parses "cpu", "gpu", "cuda" or "cuda:N". */
Device parseDevice(const std::string& s);

#endif // CENSORCORE_PIPELINE_CONFIG_H
