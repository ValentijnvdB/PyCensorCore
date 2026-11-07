#ifndef CENSORCORE_VIDEO_JOB_H
#define CENSORCORE_VIDEO_JOB_H

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "../config/censor_config.h"

struct VideoJob {
    // --- input ---
    std::string                             job_id;
    std::filesystem::path                   video_path;
    std::filesystem::path                   output_path;
    std::optional<std::filesystem::path>    avi_path;           // if absent, a temp path is derived
    std::optional<std::filesystem::path>    cache_base_dir;
    int                                     size            = 0;  // 0 = each model's own input size
    double                                  censor_fps      = 15;
    std::optional<CensorConfig>             config;     // required unless early_exit

    // --- control flags ---
    bool early_exit                                         = false;
    bool override_cache                                     = false;
    bool skip_existing                                      = false;
    bool use_cache                                          = true;

    // --- set by pipeline ---
    bool success                                            = false;
    bool skipped                                            = false;
    std::optional<std::string>              error;
    std::optional<std::filesystem::path>    result;             // final output path on success
};

#endif
