#include "process.h"

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <opencv2/imgproc.hpp>

#include "../geometry/polygon.h"

// ---------------------------- Forward declarations ----------------------------

static std::string generateOverlay(const Overlay& overlayConfig, const CensorConfig& config);


// ---------------------------- toBox ----------------------------

Box toBox(
    const std::vector<cv::Point>                &points,
    const std::string                           &label,
    const float                                 score,
    const std::vector<std::vector<cv::Point>>   &clipTo,
    const double                                timestamp,
    const CensorConfig                          &config)
{
    // label must be in featuresToCensor.
    const auto it = config.features_to_censor.find(label);
    if (it == config.features_to_censor.end()) {
        throw std::runtime_error("toBox: label '" + label + "' not found in features_to_censor");
    }
    const CensorBox& censorBox = it->second;

    // Safety margin: 0.1 makes the shape 10% wider (5% on each side).
    const std::vector<cv::Point> expandedPoints = scaleShape(
        points, 1.0f + censorBox.width_area_safety, 1.0f + censorBox.height_area_safety);

    // Time range
    const double halfTime = censorBox.time_safety / 2.0;
    const double start    = std::max(timestamp - halfTime, 0.0);
    const double end      = timestamp + halfTime;

    // Overlay
    std::string overlayStr;

    if (config.enable_overlays && censorBox.overlay.has_value()) {
        const Overlay& ov = censorBox.overlay.value();

        // Extract probability generically from either overlay type
        const float probability = std::visit([](const auto& o) { return o.probability; }, ov);

        thread_local std::mt19937 rng{ std::random_device{}() };
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);

        if (dist(rng) < probability) {
            overlayStr = generateOverlay(ov, config);
        }
    }

    auto box = createBox(
        start,
        end,
        censorBox.style,
        label,
        overlayStr,
        censorBox.overlay,
        censorBox.border,
        censorBox.inverse,
        expandedPoints,
        censorBox.shape,
        score
    );

    // clip_to: keep the largest intersection with one of the target outlines;
    // without any intersection the shape is kept as is.
    std::vector<cv::Point> best;
    double bestArea = 0;
    for (const auto &target : clipTo) {
        auto inter = intersectPolygons(box.polygon, target);
        if (inter.empty()) continue;
        if (const auto area = polygonArea(inter); area > bestArea) {
            best = inter;
            bestArea = area;
        }
    }
    if (!best.empty()) box.polygon = best;

    return box;
}

static std::vector<cv::Point> boxCorners(const std::array<float, 4>& b) {
    const float x = b[0], y = b[1], w = b[2], h = b[3];
    return {
        {static_cast<int>(x),     static_cast<int>(y)},
        {static_cast<int>(x + w), static_cast<int>(y)},
        {static_cast<int>(x + w), static_cast<int>(y + h)},
        {static_cast<int>(x),     static_cast<int>(y + h)},
    };
}

// ---------------------------- buildBoxes ----------------------------

std::vector<Box> buildBoxes(
    const StageDetections           &detections,
    const std::vector<std::string>  &stageOrder,
    const double                    timestamp,
    const CensorConfig              &config)
{
    const auto censored = [&](const Detection& d) -> const CensorBox* {
        const auto it = config.features_to_censor.find(d.label);
        return it != config.features_to_censor.end() && d.score >= it->second.min_probability ? &it->second : nullptr;
    };

    // Outlines of every clip_to target that passes its threshold.
    std::map<std::string, std::vector<std::vector<cv::Point>>> outlines;
    for (const auto& [target, minProb] : config.clip_min_probability) {
        auto& list = outlines[target];
        for (const auto& [_, dets] : detections)
            for (const auto& d : dets)
                if (d.label == target && d.score >= minProb)
                    list.insert(list.end(), d.polygons.begin(), d.polygons.end());
    }

    std::vector<Box> boxes;
    for (const auto& stage : stageOrder) {
        const auto it = detections.find(stage);
        if (it == detections.end()) continue;
        for (const auto& d : it->second) {
            const CensorBox* box = censored(d);
            if (!box) continue;

            std::vector<std::vector<cv::Point>> clipTo;
            for (const auto& target : box->clip_to) {
                const auto& o = outlines[target];
                clipTo.insert(clipTo.end(), o.begin(), o.end());
            }

            if (d.polygons.empty()) {
                boxes.push_back(toBox(boxCorners(d.box), d.label, d.score, clipTo, timestamp, config));
            } else if (box->shape == DEFAULT || box->shape == MASK) {
                // One censor box per outline part.
                for (const auto& part : d.polygons)
                    boxes.push_back(toBox(part, d.label, d.score, clipTo, timestamp, config));
            } else {
                // ELLIPSE/CIRCLE/RECTANGLE are fitted around all parts together.
                std::vector<cv::Point> all;
                for (const auto& part : d.polygons) all.insert(all.end(), part.begin(), part.end());
                boxes.push_back(toBox(all, d.label, d.score, clipTo, timestamp, config));
            }
        }
    }
    return boxes;
}

// ---------------------------- generateOverlay ----------------------------
namespace fs = std::filesystem;

/** Every regular file under the targets (recursively). */
static std::vector<fs::path> scanStickers(const std::vector<fs::path>& targets) {
    std::vector<fs::path> all_files;
    for (const auto& target : targets) {
        std::error_code ec;
        if (!fs::is_directory(target, ec)) continue;

        for (auto it = fs::recursive_directory_iterator(target, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator();
             it.increment(ec))
        {
            if (ec) { ec.clear(); continue; }  // skip bad entries
            if (fs::is_regular_file(it->path(), ec))
                all_files.push_back(fs::absolute(it->path(), ec));
        }
    }
    return all_files;
}

/**
 * The sticker files of a stickers folder + categories. Scanning the folder for
 * every box on every frame is slow on live streams and videos, so the list is
 * kept for a few seconds; stickers added while running are picked up after that.
 */
static std::shared_ptr<const std::vector<fs::path>> stickerFiles(const fs::path& base_path,
                                                                 const std::vector<std::string>& subdirs) {
    using Clock = std::chrono::steady_clock;
    constexpr auto MAX_AGE = std::chrono::seconds(5);
    struct Entry { Clock::time_point scanned; std::shared_ptr<const std::vector<fs::path>> files; };
    static std::mutex mutex;
    static std::map<std::string, Entry> cache;

    std::string key = base_path.string();
    for (const auto& s : subdirs) key += '\0' + s;

    {
        std::lock_guard lock(mutex);
        if (const auto it = cache.find(key); it != cache.end() && Clock::now() - it->second.scanned < MAX_AGE)
            return it->second.files;
    }

    std::vector<fs::path> targets;
    if (subdirs.empty()) {
        targets.push_back(base_path);
    } else {
        for (const auto& s : subdirs)
            targets.emplace_back(base_path / s);
    }
    auto files = std::make_shared<const std::vector<fs::path>>(scanStickers(targets));

    std::lock_guard lock(mutex);
    cache[key] = Entry{Clock::now(), files};
    return files;
}

/**
 * Pick a random file from the sub-folders of the stickers directory.
 * @param base_path The stickers root folder.
 * @param subdirs List of subdirectories to search within; empty searches all of base_path.
 * @return Absolute path of the picked file, or "" if none was found.
 */
static std::string pickSticker(const fs::path& base_path, const std::vector<std::string>& subdirs) {
    const auto files = stickerFiles(base_path, subdirs);
    if (files->empty()) return "";

    static thread_local std::mt19937 rng{ std::random_device{}() };
    std::uniform_int_distribution<size_t> dist(0, files->size() - 1);
    return (*files)[dist(rng)].string();
}


/**
 * Generates an overlay string from the overlay config.
 * Mirrors the Python generate_overlay() call — extend this to match your
 * actual overlay generation logic.
 */
static std::string generateOverlay(const Overlay& overlayConfig, const CensorConfig& config) {
    return std::visit([&](const auto& ov) -> std::string {
        using T = std::decay_t<decltype(ov)>;

        if constexpr (std::is_same_v<T, OvText>) {
            if (ov.values.empty()) return "";
            static thread_local std::mt19937 rng{ std::random_device{}() };
            std::uniform_int_distribution<size_t> dist(0, ov.values.size() - 1);
            return ov.values[dist(rng)];

        } else if constexpr (std::is_same_v<T, OvSticker>) {
            return pickSticker(config.stickers_dir, ov.categories);
        }

        return "";
    }, overlayConfig);
}