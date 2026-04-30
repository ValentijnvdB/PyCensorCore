#ifndef CENSORCORE_VIDEO_PIPELINE_H
#define CENSORCORE_VIDEO_PIPELINE_H

#include <filesystem>
#include <map>
#include <memory>
#include <vector>
#include <opencv2/videoio.hpp>

#include "video_job.h"
#include "../pipeline/image_pipeline.h"
#include "../detection/runner/detection.h"


// -------------------------------- Cache types --------------------------------

// Maps frame_number -> ProcessedOutput for all cached frames of a single video.
using VideoDetectionOutput = std::map<unsigned int, ImageDetectionOutput>;

// -------------------------------- Cache I/O --------------------------------

/**
 * Derive the cache file path for a given video path and detection size.
 * e.g. <cache_base_dir>/<stem>_<size>.bin
 */
std::filesystem::path videoCachePath(
    const std::filesystem::path &video_path,
    int size,
    const std::filesystem::path &cache_base_dir);

/**
 * Read a VideoFrameCache from a binary file.
 * Returns an empty map if the file does not exist or is malformed.
 */
VideoDetectionOutput readVideoCache(const std::filesystem::path &path);

/**
 * Write a VideoFrameCache to a binary file.
 * Overwrites any existing file.
 */
void writeVideoCache(const std::filesystem::path &path, const VideoDetectionOutput &data);

// -------------------------------- Frame sampling --------------------------------

/**
 * Generate the sequence of frame indices to analyze, honoring censor_fps.
 * Mirrors the Python censor_frames() generator exactly.
 */
std::vector<unsigned int> censorFrames(double censor_fps, double video_fps, int max_frames);

// -------------------------------- VideoPipeline--------------------------------

class VideoPipeline {
public:
    /**
     * Create a VideoPipeline that owns its own ImagePipeline internally.
     * @param max_workers  forwarded to ImagePipeline constructor.
     * @param max_concurrent_jobs maximum active jobs at the time
     */
    explicit VideoPipeline(int max_workers, int max_concurrent_jobs);

    /**
     * Create a VideoPipeline that wraps an existing, already-started ImagePipeline.
     * The caller retains ownership; the pipeline must outlive this object.
     */
    explicit VideoPipeline(ImagePipeline *pipeline, int max_concurrent_jobs);

    ~VideoPipeline();

    /**
     * Process a single video synchronously.  Blocks until the video is fully
     * censored and written to disk (or an error occurs).
     * The returned VideoJob has success/error populated.
     */
    VideoJob submit(VideoJob job) const;

private:
    int _max_concurrent_jobs;

    // Detection pass --------------------------------
    VideoDetectionOutput runDetection(
        const VideoJob              &job,
        cv::VideoCapture            &cap,
        double                       video_fps,
        int                          num_frames,
        const VideoDetectionOutput  &existing_cache) const;

    // Censor pass --------------------------------
    static void applyCensor(
        const VideoJob              &job,
        cv::VideoCapture            &cap,
        const std::filesystem::path &avi_path,
        const VideoDetectionOutput  &cache,
        int                          num_frames,
        int                          vid_w,
        int                          vid_h,
        double                       video_fps) ;

    // ffmpeg helpers --------------------------------
    static void writeVideo(
        const std::filesystem::path &avi_path,
        const std::filesystem::path &video_path,
        const std::filesystem::path &output_path,
        bool has_audio);

    static void writeGif(
        const std::filesystem::path &avi_path,
        const std::filesystem::path &output_path);

    // Ownership --------------------------------
    std::unique_ptr<ImagePipeline>  _owned_pipeline;    // non-null iff we created it
    ImagePipeline                  *_pipeline = nullptr; // always valid during submit()
};

#endif //CENSORCORE_VIDEO_PIPELINE_H
