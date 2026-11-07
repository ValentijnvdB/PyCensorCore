#include "video_pipeline.h"

#include <cassert>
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

#include "../pipeline/pipeline_utils.h"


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

// ------------------------------------------------------------------------
//  Public cache API
// ------------------------------------------------------------------------

std::filesystem::path videoCachePath(
        const std::filesystem::path &video_path,
        const int size,
        const std::filesystem::path &cache_base_dir) {
    const std::string stem = video_path.stem().string()
                     + "_" + std::to_string(size)
                     + ".bin";
    return cache_base_dir / stem;
}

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

VideoPipeline::VideoPipeline(CoreConfig config, const int max_workers, const int max_concurrent_jobs)
    : _max_concurrent_jobs(max_concurrent_jobs)
    , _owned_pipeline(std::make_unique<ImagePipeline>(std::move(config), max_workers))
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

VideoJob VideoPipeline::submit(VideoJob job) const {
    // ------------------------------------ Pre-condition checks ------------------------------------
    if (!std::filesystem::is_regular_file(job.video_path)) {
        job.error = "Video file not found: " + job.video_path.string();
        return job;
    }

    if (job.skip_existing && std::filesystem::exists(job.output_path)) {
        job.skipped = true;
        job.success = true;
        return job;
    }

    // ------------------------------------ Resolve avi_path ------------------------------------
    const std::filesystem::path avi_path = job.avi_path.value_or(
        job.output_path.parent_path() / (job.output_path.stem().string() + "_tmp.avi")
    );

    try {
        submitImpl(job, avi_path);
    } catch (const std::exception &e) {
        job.success = false;
        job.error   = e.what();
    }

    std::error_code ec;
    std::filesystem::remove(avi_path, ec);  // never leave the temporary AVI behind
    return job;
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

    // ------------------------------------ Cache ------------------------------------
    VideoDetectionOutput existing_cache;
    std::filesystem::path cache_path;

    if (job.use_cache && job.cache_base_dir.has_value()) {
        cache_path     = videoCachePath(job.video_path, job.size, *job.cache_base_dir);
        existing_cache = job.override_cache ? VideoDetectionOutput{} : readVideoCache(cache_path, _pipeline->config());
    }

    // ------------------------------------ Detection pass ------------------------------------
    VideoDetectionOutput frame_cache = runDetection(job, cap, video_fps, num_frames, existing_cache);

    if (job.use_cache && job.cache_base_dir.has_value())
        writeVideoCache(cache_path, frame_cache, _pipeline->config());

    if (job.early_exit) {
        job.success = true;
        return;
    }

    // Filter
    for (auto &[fid, vfc]: frame_cache) {
        if (!vfc.features.has_value())
            throw std::runtime_error("Features did not have a value for frame " + std::to_string(fid));
        const auto features = filterFeatures(vfc.features.value(), job.config.features_to_censor);
        vfc.features = features;
        if (vfc.bodies.has_value()) {
            auto bodies = filterBodies(vfc.bodies.value(), job.config.body_conf_threshold);
            vfc.bodies = bodies;
        }
    }

    // ------------------------------------ Censor pass ------------------------------------
    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    applyCensor(job, cap, avi_path, frame_cache, num_frames, vid_w, vid_h, video_fps);

    // ------------------------------------ Re-encode ------------------------------------
    const std::string ext = job.output_path.extension().string();
    if (ext == ".gif") {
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

VideoDetectionOutput VideoPipeline::runDetection(
        const VideoJob        &job,
        cv::VideoCapture      &cap,
        double                 video_fps,
        int                    num_frames,
        const VideoDetectionOutput &existing_cache) const {
    double censor_fps = job.censor_fps;
    if (censor_fps <= 0.0 || censor_fps > video_fps)
        censor_fps = video_fps;

    // Which frames do we still need to detect?
    std::vector<unsigned int> all_frames = censorFrames(censor_fps, video_fps, num_frames);

    // Start from the existing cache and add only missing frames.
    VideoDetectionOutput cache = existing_cache;

    // Ordered list of frame indices we actually need to submit.
    std::vector<unsigned int> needed;
    for (unsigned int fid : all_frames) {
        if (cache.find(fid) == cache.end())
            needed.push_back(fid);
    }

    if (needed.empty()) return cache;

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
    futures.reserve(_max_concurrent_jobs);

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

    unsigned int update_interval_percentage = 5;
    unsigned int next_user_update = num_frames * update_interval_percentage/100;
    unsigned int completed_frames = 0;

    size_t remaining = needed.size();
    while (remaining > 0) {
        // Poll for any completed future.
        for (auto it = futures.begin(); it != futures.end(); ) {
            auto &fut = it->second;
            if (fut.wait_for(std::chrono::milliseconds(1)) == std::future_status::ready) {
                auto completed = fut.get();
                auto fid = static_cast<unsigned int>(std::stoul(completed->job_id));

                if (completed->success && completed->result.has_value()) {
                    ImageDetectionOutput pr;
                    pr.features = completed->result->features;
                    pr.bodies   = completed->result->bodies;
                    pr.eyes     = completed->result->eyes;
                    cache[fid]  = std::move(pr);
                }

                it = futures.erase(it);
                --remaining;
                completed_frames++;
                // Refill the pipeline.
                submit_pending();
            } else {
                ++it;
            }

            if (completed_frames >= next_user_update) {
                std::cout << "Frames done: " << completed_frames << "/" << num_frames << std::endl;
                next_user_update += num_frames * update_interval_percentage/100;
            }
        }
    }

    return cache;
}

// ------------------------------------------------------------------------
//  applyCensor()
// ------------------------------------------------------------------------

void VideoPipeline::applyCensor(
        const VideoJob              &job,
        cv::VideoCapture            &cap,
        const std::filesystem::path &avi_path,
        const VideoDetectionOutput       &cache,
        int                          num_frames,
        int                          vid_w,
        int                          vid_h,
        double                       video_fps)
{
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

    const bool full_body_censor = job.config.features_to_censor.find("FULL_BODY") != job.config.features_to_censor.end();

    for (int i = 0; i < num_frames; ++i) {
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

            const ImageDetectionOutput &pr = cache_it->second;
            const auto &bodies = pr.bodies.value_or(std::vector<Body>{});

            if (pr.features.has_value()) {
                for (const auto &det : *pr.features)
                    live_boxes.push_back(toBox(det, bodies, frame_ts, job.config));

            }
            if (pr.eyes.has_value()) {
                for (const auto &eye: pr.eyes.value()) {
                    if (job.config.features_to_censor.find(eye.label) == job.config.features_to_censor.end()) continue;
                    live_boxes.push_back(convertEyes(eye, bodies, frame_ts, job.config));
                }
            }

            // body boxes if required
            if (full_body_censor && pr.bodies.has_value()) {
                for (const auto &body : pr.bodies.value()) {
                    live_boxes.push_back(convertBody(body, frame_ts, job.config));
                }
            }
            ++cache_it;
        }

        // Apply censor — reuse a persistent vector to avoid per-frame heap
        // churn from copying Box objects (each carries polygon + overlay vectors).
        active.assign(live_boxes.begin(), live_boxes.end());
        applyCensorBoxes(frame, active, job.config);

        // Write raw BGR bytes to ffmpeg.
        std::fwrite(frame.data, 1, vid_w * vid_h * 3, pipe);
    }

    if (const int status = ::pclose(pipe); status != 0)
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
    std::string cmd;
    if (has_audio) {
        cmd =
            "ffmpeg -y -loglevel error -stats"
            " -i " + shellQuote(avi_path) +
            " -i " + shellQuote(video_path) +
            " -c:a copy -c:v libx264 -crf 21 -preset veryfast"
            " -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\""
            " -map 0:0 -map 1:a -shortest"
            " " + shellQuote(output_path);
    } else {
        cmd =
            "ffmpeg -y -loglevel error -stats"
            " -i " + shellQuote(avi_path) +
            " -c:v libx264 -crf 21 -preset veryfast"
            " -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\""
            " " + shellQuote(output_path);
    }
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