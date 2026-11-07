#include "process.h"

#include <random>
#include <opencv2/imgproc.hpp>

#include "../geometry/polygon.h"

// ---------------------------- Forward declarations ----------------------------

static std::string generateOverlay(const Overlay& overlayConfig, const CensorConfig& config);


// ---------------------------- processDetection ----------------------------

Box toBox(
    const std::vector<cv::Point>    &points,
    const std::string               &label,
    const float                     score,
    const std::vector<Body>         &bodies,
    const double                    timestamp,
    CensorConfig                    config)
{
    // label must be in featuresToCensor.
    const auto it = config.features_to_censor.find(label);
    if (it == config.features_to_censor.end()) {
        throw std::runtime_error("toBox: label '" + label + "' not found in features_to_censor");
    }
    const CensorBox& censorBox = it->second;

    // Expand corners outward
    const cv::Point center = boundingBoxCenter(points);
    const float offsetX = static_cast<float>(center.x) * censorBox.width_area_safety  / 2.0f;
    const float offsetY = static_cast<float>(center.y) * censorBox.height_area_safety / 2.0f;
    const std::vector<cv::Point> expandedPoints = expandShape(points, offsetX, offsetY);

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

    // Compute intersection between bodies and the polygon
    std::vector<cv::Point> best;
    double bestArea = 0;
    for (const auto &[bodyShape, _] : bodies) {
        auto inter = intersectPolygons(box.polygon, bodyShape);
        if (inter.empty()) continue;
        if (const auto area = polygonArea(inter); area > bestArea) {
            best = inter;
            bestArea = area;
        }
    }
    // no intersection found -> take original polygon
    if (!best.empty()) box.polygon = best;

    return box;
}

Box toBox(
    const Detection &detection,
    const std::vector<Body> &bodies,
    const double timestamp,
    const CensorConfig &config) {
    // Derive the 4 corners from [x, y, w, h]
    const float x = detection.box[0];
    const float y = detection.box[1];
    const float w = detection.box[2];
    const float h = detection.box[3];

    std::vector<cv::Point> corners;
    corners.emplace_back(static_cast<int>(x),     static_cast<int>(y));      // top-left
    corners.emplace_back(static_cast<int>(x + w), static_cast<int>(y));      // top-right
    corners.emplace_back(static_cast<int>(x + w), static_cast<int>(y + h));  // bottom-right
    corners.emplace_back(static_cast<int>(x),     static_cast<int>(y + h));  // bottom-left

    return toBox(corners, detection.label, detection.score, bodies, timestamp, config);
}

// ---------------------------- generateOverlay ----------------------------
namespace fs = std::filesystem;

/**
 * Pick a random file from the sub-folders.
 * @param subdirs List of subdirectories to search within.
 * @return Relative path from the current working directory to the picked file.
 */
static std::string pickSticker(const std::vector<std::string>& subdirs) {
    std::vector<fs::path> all_files;

    // 1. Determine which paths to search.
    // If subdirs is empty, we search the current working directory (root).
    std::vector<fs::path> targets;
    const fs::path base_path = fs::current_path() / "data/stickers";
    if (subdirs.empty()) {
        targets.push_back(base_path);
    } else {
        for (const auto& s : subdirs) {
            targets.emplace_back(base_path / s);
        }
    }

    // 2. Recursively find all regular files in those directories
    for (const auto& target : targets) {
        if (!fs::exists(target) || !fs::is_directory(target)) continue;

        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(target, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator();
             it.increment(ec))
        {
            if (ec) { ec.clear(); continue; }  // skip bad entries
            if (fs::is_regular_file(it->path()))
                all_files.push_back(it->path());
        }
    }

    // 3. If no files were found, return an empty string
    if (all_files.empty()) {
        return "";
    }

    // 4. Pick a random index
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, all_files.size() - 1);

    const fs::path picked = all_files[dis(gen)];

    // 5. Return the path relative to the current working directory
    return fs::relative(picked, fs::current_path()).string();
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
            return pickSticker(ov.categories);
        }

        return "";
    }, overlayConfig);
}