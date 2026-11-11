#ifndef CENSORCORE_VIDEO_PIPELINE_H
#define CENSORCORE_VIDEO_PIPELINE_H

#include <filesystem>
#include <map>
#include <memory>
#include <vector>
#include <opencv2/videoio.hpp>

#include "video_job.h"
#include "../pipeline/image_pipeline.h"
#include "../cache_utils.h"


/**
 * The cache file of a video, named after its contents (not its file name), so the same video under another name
 * or in another folder finds it: <cache_base_dir>/<hash>.video.bin. Reads the whole file.
 */
std::filesystem::path videoCachePath(
    const std::filesystem::path &video_path,
    const std::filesystem::path &cache_base_dir);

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
     * @param config       model settings forwarded to the ImagePipeline.
     * @param max_workers  forwarded to ImagePipeline constructor.
     * @param max_concurrent_jobs maximum active jobs at the time
     * @param mode         forwarded to the ImagePipeline: 's' or 'p'
     */
    explicit VideoPipeline(const PipelineConfig& config, int max_workers, int max_concurrent_jobs, char mode = 's');

    /**
     * Create a VideoPipeline that wraps an existing, already-started ImagePipeline.
     * The caller retains ownership; the pipeline must outlive this object.
     */
    explicit VideoPipeline(ImagePipeline *pipeline, int max_concurrent_jobs);

    ~VideoPipeline();

    /**
     * Process a single video synchronously.  Blocks until the video is fully
     * censored and written to disk (or an error occurs, or job.cancel() is called).
     * Fills in job.success/error/result and updates job.phase/frames_done/frames_total
     * while it runs; phase ends at Done in every case. A cancelled job ends with
     * error "cancelled" and leaves no output file or temporary AVI behind.
     */
    void submit(VideoJob &job) const;

private:
    int _max_concurrent_jobs;

    /** Body of submit(); throws on failure. submit() catches and cleans up. */
    void submitImpl(VideoJob &job, const std::filesystem::path &avi_path) const;

    // Detection pass --------------------------------
    /** Analyses the frames whose cached detections are incomplete; updates `cache`. */
    void runDetection(
        VideoJob                                 &job,
        cv::VideoCapture                         &cap,
        double                                    video_fps,
        int                                       num_frames,
        VideoCache                               &cache,
        const std::map<std::string, std::string> &fingerprints) const;

    // Censor pass --------------------------------
    void applyCensor(
        VideoJob                                 &job,
        cv::VideoCapture                         &cap,
        const std::filesystem::path              &avi_path,
        const VideoCache                         &cache,
        const std::map<std::string, std::string> &fingerprints,
        int                                       num_frames,
        int                                       vid_w,
        int                                       vid_h,
        double                                    video_fps) const;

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
