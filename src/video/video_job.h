#ifndef CENSORCORE_VIDEO_JOB_H
#define CENSORCORE_VIDEO_JOB_H

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "../config/censor_config.h"

/** Phases a VideoJob goes through while VideoPipeline::submit() runs. */
enum class VideoPhase : int { None = 0, Detecting, Censoring, Encoding, Done };

/** "detecting", "censoring", "encoding", "done"; nullptr for None. */
inline const char* toString(const VideoPhase phase) {
    switch (phase) {
        case VideoPhase::Detecting: return "detecting";
        case VideoPhase::Censoring: return "censoring";
        case VideoPhase::Encoding:  return "encoding";
        case VideoPhase::Done:      return "done";
        default:                    return nullptr;
    }
}

/** Thrown inside the pipeline when a VideoJob is cancelled; submit() turns it into error "cancelled". */
struct VideoCancelled : std::exception {
    [[nodiscard]] const char* what() const noexcept override { return "cancelled"; }
};

/**
 * A video to censor. Not copyable: the progress and cancel fields are atomics, read and written from other
 * threads while VideoPipeline::submit() runs.
 */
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

    // --- progress and cancel (thread-safe) ---
    std::atomic<VideoPhase>                 phase{VideoPhase::None};
    std::atomic<int64_t>                    frames_done{0};      // frames finished in the current phase
    std::atomic<int64_t>                    frames_total{0};     // frames in the current phase; 0 = none/unknown
    std::atomic<bool>                       cancelled{false};

    VideoJob() = default;
    VideoJob(const VideoJob&) = delete;
    VideoJob& operator=(const VideoJob&) = delete;

    /** Ask the job to stop as soon as possible. Never blocks; callable from any thread. */
    void cancel() { cancelled.store(true); }

    /** Throws VideoCancelled if cancel() was called. */
    void checkCancelled() const { if (cancelled.load()) throw VideoCancelled(); }

    /** Start a phase: the counters are set before the phase, so a reader never sees stale counts. */
    void startPhase(const VideoPhase p, const int64_t total = 0) {
        frames_total.store(total);
        frames_done.store(0);
        phase.store(p);
    }
};

#endif
