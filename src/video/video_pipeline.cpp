#include "video_pipeline.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <opencv2/videoio.hpp>

#include "../censor.h"
#include "../types/job.h"

#include "../detection/process.h"



// --------------------------------------------------------------------------
//  Binary serialization helpers
//
//  File layout for VideoFrameCache:
//
//    [uint32_t]  magic   = 0x5643_4348  ('VCCH')
//    [uint32_t]  version = 2
//    [uint32_t]  n_frames
//    for each frame:
//      [uint32_t]   frame_number
//      [uint32_t]   n_detections
//      for each Detection:
//        [uint32_t]   label_len
//        [char * label_len]
//        [float]      score
//        [float * 4]  box   (x, y, w, h)
//        [double]     timestamp
//      [uint32_t]   n_bodies
//      for each Body:
//        [float]      score
//        [uint32_t]   n_points
//        for each cv::Point:
//          [int32_t]  x
//          [int32_t]  y
//      [uint32_t]   n_eyes
//      for each Eyes:
//        [uint32_t]   label_len
//        [char * label_len]
//        [uint32_t]   n_points
//        for each cv::Point:
//          [int32_t]  x
//          [int32_t]  y
// --------------------------------------------------------------------------


// ------------------------------------ ffmpeg command helpers ------------------------------------

// Quote a path for /bin/sh: wrap in single quotes and escape embedded ones,
// so spaces, quotes, `$` and backticks in file names are passed literally.
static std::string shellQuote(const std::filesystem::path &path) {
    std::string out = "'";
    for (const char c : path.string()) {
        if (c == '\'') out += "'\\''";
        else            out += c;
    }
    out += "'";
    return out;
}

 bool fileHasAudio(const std::filesystem::path &video_path) {
    // Run ffprobe and check for an audio stream.
    const std::string cmd = "ffprobe -v error -select_streams a:0 -show_entries stream=codec_type "
                            "-of default=noprint_wrappers=1:nokey=1 " +
                            shellQuote(video_path) + " 2>/dev/null";
    std::FILE *pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return false;
    char buf[16] = {};
    const bool read = std::fgets(buf, sizeof(buf), pipe) != nullptr;
    ::pclose(pipe);
    return read && std::string(buf).find("audio") != std::string::npos;
}

static void runCommand(const std::string &cmd) {
    const int status = std::system(cmd.c_str());  // NOLINT(concurrency-mt-unsafe)
    if (status != 0)
        throw std::runtime_error("ffmpeg failed (status " + std::to_string(status) + "): " + cmd);
}

// Lowercase extension including the dot (".mp4"); user-supplied names may be ".MP4".
static std::string lowerExtension(const std::filesystem::path &path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

// ffmpeg video codec arguments per output container. WebM can't hold H.264, so it gets VP9.
static std::string videoCodecArgs(const std::string &container) {
    if (container == ".webm")
        return "-c:v libvpx-vp9 -crf 32 -b:v 0 -deadline good -cpu-used 4 -row-mt 1";
    return "-c:v libx264 -crf 21 -preset veryfast";
}

// Copy the audio when the container stays the same (or is mkv, which takes any codec, or an
// unknown one); otherwise re-encode to a codec the output container supports.
static std::string audioCodec(const std::string &output_container, const std::string &input_container) {
    static const std::unordered_map<std::string, std::string> codecs = {
        {".mp4", "aac"}, {".m4v", "aac"}, {".mov", "aac"}, {".webm", "libopus"}, {".avi", "libmp3lame"},
    };
    const auto it = codecs.find(output_container);
    if (output_container == input_container || it == codecs.end()) return "copy";
    return it->second;
}

// ------------------------------------------------------------------------
//  Public cache API
// ------------------------------------------------------------------------

// The input size is part of each model's cache fingerprint, so it is not in the file name.
std::filesystem::path videoCachePath(
        const std::filesystem::path &video_path,
        const std::filesystem::path &cache_base_dir) {
    return cache_base_dir / (hashFile(video_path) + ".video.bin");
}

namespace {

/** Writes the cache; a failure costs time later, but must not fail (or hide the error of) the job. */
void saveVideoCache(const std::filesystem::path &cache_path, const VideoCache &cache) {
    try {
        writeVideoCache(cache_path, cache);
    } catch (const std::exception &e) {
        std::cerr << "[censor_core] WARNING: could not write the video cache " << cache_path.string()
                  << ": " << e.what() << std::endl;
    }
}

}  // namespace

// ------------------------------------------------------------------------
//  Frame sampling
// ------------------------------------------------------------------------

std::vector<unsigned int> censorFrames(const double censor_fps, const double video_fps, const int max_frames) {
    std::vector<unsigned int> frames;
    const double factor = video_fps / censor_fps;
    for (int i = 0; i < max_frames; ++i) {
        auto frame = static_cast<unsigned int>(std::floor(static_cast<double>(i) * factor));
        if (static_cast<int>(frame) >= max_frames) break;
        frames.push_back(frame);
    }
    return frames;
}

// ------------------------------------------------------------------------
//  VideoPipeline — construction / destruction
// ------------------------------------------------------------------------

VideoPipeline::VideoPipeline(const PipelineConfig& config, const int max_workers, const int max_concurrent_jobs,
                             const char mode)
    : _max_concurrent_jobs(max_concurrent_jobs)
    , _owned_pipeline(std::make_unique<ImagePipeline>(config, max_workers, mode))
    , _pipeline(_owned_pipeline.get())
{
    _owned_pipeline->start();
}

VideoPipeline::VideoPipeline(ImagePipeline *pipeline, const int max_concurrent_jobs)
    : _max_concurrent_jobs(max_concurrent_jobs)
    ,_owned_pipeline(nullptr)
    , _pipeline(pipeline)
{
    assert(pipeline && "VideoPipeline: supplied ImagePipeline must not be null");
}

VideoPipeline::~VideoPipeline() {
    if (_owned_pipeline) _owned_pipeline->stop();
}

// ------------------------------------------------------------------------
//  submit()  — main entry point, runs synchronously
// ------------------------------------------------------------------------

void VideoPipeline::submit(VideoJob &job) const {
    // phase ends at Done in every exit path (also after an error or a cancel).
    struct DoneGuard {
        VideoJob &job;
        ~DoneGuard() { job.phase.store(VideoPhase::Done); }
    } done_guard{job};

    // ------------------------------------ Pre-condition checks ------------------------------------
    if (!std::filesystem::is_regular_file(job.video_path)) {
        job.error = "Video file not found: " + job.video_path.string();
        return;
    }

    if (job.skip_existing && std::filesystem::exists(job.output_path)) {
        job.skipped = true;
        job.success = true;
        return;
    }

    // ------------------------------------ Resolve avi_path ------------------------------------
    const std::filesystem::path avi_path = job.avi_path.value_or(
        job.output_path.parent_path() / (job.output_path.stem().string() + "_tmp.avi")
    );

    try {
        job.checkCancelled();  // a job cancelled beforehand does no work at all
        submitImpl(job, avi_path);
    } catch (const VideoCancelled &) {
        job.success = false;
        job.error   = "cancelled";
    } catch (const std::exception &e) {
        job.success = false;
        job.error   = e.what();
    }

    std::error_code ec;
    std::filesystem::remove(avi_path, ec);  // never leave the temporary AVI behind
}

void VideoPipeline::submitImpl(VideoJob &job, const std::filesystem::path &avi_path) const {
    // ------------------------------------ Open capture ------------------------------------
    cv::VideoCapture cap(job.video_path.string());
    if (!cap.isOpened())
        throw std::runtime_error("Failed to open video: " + job.video_path.string());

    const double video_fps  = cap.get(cv::CAP_PROP_FPS);
    const int    vid_w      = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int    vid_h      = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    // Get frame count; fall back to OpenCV estimate if ffprobe fails.
    const int num_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    if (!job.config && !job.early_exit)
        throw std::runtime_error("a VideoJob needs a censor config (or early_exit=True)");
    if (job.config) _pipeline->graph().validate(*job.config);

    // ------------------------------------ Cache ------------------------------------
    const auto fingerprints = _pipeline->graph().fingerprints(job.size);
    VideoCache cache;
    std::filesystem::path cache_path;

    if (job.use_cache && job.cache_base_dir.has_value()) {
        cache_path = videoCachePath(job.video_path, *job.cache_base_dir);
        if (!job.override_cache) cache = readVideoCache(cache_path);
    }

    // ------------------------------------ Detection pass ------------------------------------
    try {
        runDetection(job, cap, video_fps, num_frames, cache, fingerprints);
    } catch (...) {
        // Also after a cancel or an error: the next job only detects the frames still missing.
        if (!cache_path.empty()) saveVideoCache(cache_path, cache);
        throw;
    }
    if (!cache_path.empty()) saveVideoCache(cache_path, cache);

    if (job.early_exit) {
        job.success = true;
        return;
    }

    // ------------------------------------ Censor pass ------------------------------------
    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    applyCensor(job, cap, avi_path, cache, fingerprints, num_frames, vid_w, vid_h, video_fps);

    // ------------------------------------ Re-encode ------------------------------------
    job.checkCancelled();
    job.startPhase(VideoPhase::Encoding);
    // The output is encoded from the censored AVI, so a .gif works whatever the input format.
    if (lowerExtension(job.output_path) == ".gif") {
        writeGif(avi_path, job.output_path);
    } else {
        const bool has_audio = fileHasAudio(job.video_path);
        writeVideo(avi_path, job.video_path, job.output_path, has_audio);
    }

    job.result  = job.output_path;
    job.success = true;
}

// ------------------------------------------------------------------------
//  runDetection()
// ------------------------------------------------------------------------

void VideoPipeline::runDetection(
        VideoJob                                 &job,
        cv::VideoCapture                         &cap,
        const double                              video_fps,
        const int                                 num_frames,
        VideoCache                               &cache,
        const std::map<std::string, std::string> &fingerprints) const {
    double censor_fps = job.censor_fps;
    if (censor_fps <= 0.0 || censor_fps > video_fps)
        censor_fps = video_fps;

    // Which frames do we still need to detect?
    std::vector<unsigned int> all_frames = censorFrames(censor_fps, video_fps, num_frames);

    // Frames whose cached detections lack a stage this config needs.
    const ModelGraph& graph = _pipeline->graph();
    const CensorConfig* config = job.config ? &*job.config : nullptr;
    const auto plan = graph.plan(config);

    std::vector<unsigned int> needed;
    for (unsigned int fid : all_frames) {
        const auto it = cache.find(fid);
        const auto dets = it == cache.end() ? StageDetections{} : cachedDetections(it->second, fingerprints);
        if (!graph.missing(plan, dets, config).empty())
            needed.push_back(fid);
    }

    job.startPhase(VideoPhase::Detecting, static_cast<int64_t>(needed.size()));
    if (needed.empty()) return;

    // ------------------------------------ Submit frames to ImagePipeline ------------------------------------
    // We read every frame sequentially (same approach as Python — random seeking
    // is slower).  We only submit a Job for frames that are in `needed`.

    // Keep an ordered index into `needed` for fast lookup.
    std::unordered_map<unsigned int, size_t> needed_index;
    needed_index.reserve(needed.size());
    for (size_t i = 0; i < needed.size(); ++i)
        needed_index[needed[i]] = i;

    // In-flight futures, keyed by frame number.
    std::unordered_map<unsigned int, std::future<std::shared_ptr<Job>>> futures;
    std::unordered_map<unsigned int, std::shared_ptr<Job>> frame_jobs;  // the same frames, to cancel them
    futures.reserve(_max_concurrent_jobs);
    frame_jobs.reserve(_max_concurrent_jobs);

    // Cancel the frames still in flight and wait for them to finish, then stop.
    auto stop_cancelled = [&]() {
        for (auto& [_, j] : frame_jobs) j->cancelled.store(true);
        for (auto& [_, f] : futures) if (f.valid()) f.wait();
        throw VideoCancelled();
    };

    size_t needed_ptr     = 0;   // next index into `needed` to submit
    unsigned int read_frame = 0; // frame counter as we read sequentially

    auto submit_pending = [&]() {
        while (needed_ptr < needed.size() &&
               static_cast<int>(futures.size()) < _max_concurrent_jobs) {
            // Advance cap to the next needed frame, reading (and discarding) frames
            // in between, just like the Python version.
            unsigned int target = needed[needed_ptr];
            while (read_frame <= target) {
                cv::Mat frame;
                if (const bool ok = cap.read(frame); !ok) return;
                if (read_frame == target) {
                    auto j          = std::make_shared<Job>();
                    j->job_id       = std::to_string(target);
                    j->image        = frame.clone();
                    j->size         = job.size;
                    j->timestamp    = static_cast<double>(target) / video_fps;
                    j->earlyExit   = true;   // detection only, no write
                    j->useCache    = false;
                    j->config       = job.config;

                    frame_jobs[target] = j;
                    futures[target] = _pipeline->submit(j);
                }
                ++read_frame;
            }
            ++needed_ptr;
        }
    };

    std::cout << "Running models" << std::endl;
    // Seed the pipeline.
    submit_pending();

    // Report every 5% of the frames this pass detects (not of the whole video: only the
    // frames sampled at censor_fps and missing from the cache are detected).
    const size_t report_step = std::max<size_t>(1, needed.size() * 5 / 100);
    size_t next_user_update = report_step;
    unsigned int completed_frames = 0;

    size_t remaining = needed.size();
    while (remaining > 0) {
        if (job.cancelled.load()) stop_cancelled();
        // Poll for any completed future.
        for (auto it = futures.begin(); it != futures.end(); ) {
            if (job.cancelled.load()) stop_cancelled();
            auto &fut = it->second;
            if (fut.wait_for(std::chrono::milliseconds(1)) == std::future_status::ready) {
                auto completed = fut.get();
                auto fid = static_cast<unsigned int>(std::stoul(completed->job_id));

                if (!completed->success || !completed->result.has_value()) {
                    if (job.cancelled.load()) stop_cancelled();
                    // Stop reading new frames; let in-flight ones finish before throwing.
                    for (auto& [_, f] : futures) if (f.valid()) f.wait();
                    throw std::runtime_error("detection failed on frame " + std::to_string(fid) + ": "
                                             + completed->error.value_or("unknown error"));
                }
                updateCache(cache[fid], completed->result->detections, fingerprints);

                frame_jobs.erase(fid);
                it = futures.erase(it);
                --remaining;
                completed_frames++;
                job.frames_done.store(completed_frames);
                // Refill the pipeline.
                submit_pending();
            } else {
                ++it;
            }

            if (completed_frames >= next_user_update) {
                std::cout << "Frames done: " << completed_frames << "/" << needed.size() << std::endl;
                next_user_update += report_step;
            }
        }
    }

}

// ------------------------------------------------------------------------
//  applyCensor()
// ------------------------------------------------------------------------

void VideoPipeline::applyCensor(
        VideoJob                                 &job,
        cv::VideoCapture                         &cap,
        const std::filesystem::path              &avi_path,
        const VideoCache                         &cache,
        const std::map<std::string, std::string> &fingerprints,
        const int                                 num_frames,
        const int                                 vid_w,
        const int                                 vid_h,
        const double                              video_fps) const
{
    const CensorConfig& config = *job.config;
    const auto& stageOrder = _pipeline->graph().stageNames();
    // Build the ffmpeg pipe that accepts raw BGR frames and writes an AVI.
    std::string cmd =
        "ffmpeg -y -loglevel error"
        " -f rawvideo -vcodec rawvideo"
        " -s " + std::to_string(vid_w) + "x" + std::to_string(vid_h) +
        " -pix_fmt bgr24"
        " -r " + std::to_string(video_fps) +
        " -i -"
        " -an -c:v mpeg4 -qscale:v 1"
        " " + shellQuote(avi_path);

    std::FILE *pipe = ::popen(cmd.c_str(), "w");
    if (!pipe) throw std::runtime_error("applyCensor: failed to open ffmpeg pipe");

    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    job.startPhase(VideoPhase::Censoring, num_frames);

    // Iterate the cache as a cursor rather than pre-building all Box objects
    // upfront. On large videos (10k+ frames) materializing every Box ahead of
    // time causes a bad_alloc. Instead, we advance the cursor just-in-time and
    // build Boxes only when their frame becomes active.
    // std::map iterates in ascending key order, so the cursor stays in sync
    // with the monotonically increasing curr_time.
    auto cache_it = cache.cbegin();
    std::deque<Box> live_boxes;
    std::vector<Box> active;   // reused each frame to avoid repeated heap allocation
    active.reserve(32);

    bool cancelled = false;
    for (int i = 0; i < num_frames; ++i) {
        if (job.cancelled.load()) {
            cancelled = true;  // stop writing; ffmpeg is closed cleanly below
            break;
        }
        cv::Mat frame;
        if (!cap.read(frame)) break;

        const double curr_time = static_cast<double>(i) / video_fps;

        // Expire old boxes.
        while (!live_boxes.empty() && live_boxes.front().end < curr_time)
            live_boxes.pop_front();

        // Activate boxes for any cached frames whose timestamp <= curr_time.
        while (cache_it != cache.cend()) {
            double frame_ts = static_cast<double>(cache_it->first) / video_fps;
            if (frame_ts > curr_time) break;

            for (auto& box : buildBoxes(cachedDetections(cache_it->second, fingerprints), stageOrder, frame_ts, config))
                live_boxes.push_back(std::move(box));
            ++cache_it;
        }

        // Apply censor — reuse a persistent vector to avoid per-frame heap
        // churn from copying Box objects (each carries polygon + overlay vectors).
        active.assign(live_boxes.begin(), live_boxes.end());
        applyCensorBoxes(frame, active, config);

        // Write raw BGR bytes to ffmpeg.
        std::fwrite(frame.data, 1, vid_w * vid_h * 3, pipe);
        job.frames_done.store(i + 1);
    }

    const int status = ::pclose(pipe);
    if (cancelled) throw VideoCancelled();
    if (status != 0)
        throw std::runtime_error("ffmpeg failed (status " + std::to_string(status) + ") writing " + avi_path.string());
}

// ------------------------------------------------------------------------
//  writeVideo()
// ------------------------------------------------------------------------

void VideoPipeline::writeVideo(
        const std::filesystem::path &avi_path,
        const std::filesystem::path &video_path,
        const std::filesystem::path &output_path,
        bool has_audio)
{
    const std::string container = lowerExtension(output_path);
    std::string cmd =
        "ffmpeg -y -loglevel error -stats"
        " -i " + shellQuote(avi_path);
    if (has_audio)
        cmd += " -i " + shellQuote(video_path) +
               " -c:a " + audioCodec(container, lowerExtension(video_path));
    cmd += " " + videoCodecArgs(container) +
           " -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\"";
    if (has_audio)
        cmd += " -map 0:0 -map 1:a -shortest";
    cmd += " " + shellQuote(output_path);
    runCommand(cmd);
}

// ------------------------------------------------------------------------
//  writeGif()
// ------------------------------------------------------------------------

void VideoPipeline::writeGif(
        const std::filesystem::path &avi_path,
        const std::filesystem::path &output_path)
{
    // Use a palette for better quality, same as the Python version.
    std::filesystem::path palette = output_path.parent_path() / "palette_tmp.png";

    std::string cmd1 =
        "ffmpeg -y -loglevel error"
        " -i " + shellQuote(avi_path) +
        " -vf \"fps=15,scale=480:-1:flags=lanczos,palettegen\""
        " " + shellQuote(palette);
    runCommand(cmd1);

    std::string cmd2 =
        "ffmpeg -y -loglevel error"
        " -i " + shellQuote(avi_path) +
        " -i " + shellQuote(palette) +
        " -filter_complex \"fps=12,scale=480:-1:flags=lanczos[x];[x][1:v]paletteuse\""
        " -loop 0"
        " " + shellQuote(output_path);
    runCommand(cmd2);

    if (std::filesystem::exists(palette))
        std::filesystem::remove(palette);
}