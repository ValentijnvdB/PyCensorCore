#include "process.h"

#include <random>
#include <clipper2/clipper.h>
#include <opencv2/imgproc.hpp>

// ---------------------------- Forward declarations ----------------------------

static std::string generateOverlay(const Overlay& overlayConfig, const CensorConfig& config);


// ---------------------------- Polygon Intersection ----------------------------

// Returns the area of a Clipper2 path
static double pathArea(const Clipper2Lib::PathD& path)
{
    return std::abs(Clipper2Lib::Area(path));
}

// Converts a vector of cv::Point to a Clipper2 PathD.
static Clipper2Lib::PathD toPathD(const std::vector<cv::Point>& pts)
{
    Clipper2Lib::PathD path;
    path.reserve(pts.size());
    for (const auto& p : pts)
        path.emplace_back(static_cast<double>(p.x), static_cast<double>(p.y));
    return path;
}

// Returns the area of a polygon
static double polyArea(const std::vector<cv::Point> &poly)
{
    return std::abs(Clipper2Lib::Area(toPathD(poly)));
}

// Converts a Clipper2 PathD back to a vector of cv::Point.
static std::vector<cv::Point> fromPathD(const Clipper2Lib::PathD& path)
{
    std::vector<cv::Point> out;
    out.reserve(path.size());
    for (const auto& p : path)
        out.emplace_back(static_cast<int>(std::round(p.x)),
                         static_cast<int>(std::round(p.y)));
    return out;
}

// Intersects two concave (or convex) polygons without holes.
// Returns the largest resulting polygon by area, or an empty vector
// if there is no intersection.
std::vector<cv::Point> intersectPolygons(
    const std::vector<cv::Point>& p1,
    const std::vector<cv::Point>& p2)
{
    if (p1.empty() || p2.empty())
        return {};

    Clipper2Lib::PathsD subject = { toPathD(p1) };
    Clipper2Lib::PathsD clip    = { toPathD(p2) };

    // Intersect — FillRule doesn't matter for simple polygons without holes.
    Clipper2Lib::PathsD result = Clipper2Lib::Intersect(
        subject, clip, Clipper2Lib::FillRule::NonZero);

    if (result.empty())
        return {};

    // Pick the largest polygon by area.
    const auto& largest = *std::max_element(result.begin(), result.end(),
        [](const Clipper2Lib::PathD& a, const Clipper2Lib::PathD& b) {
            return pathArea(a) < pathArea(b);
        });

    return fromPathD(largest);
}

// ---------------------------- expandShape ----------------------------

std::vector<cv::Point> expandShape(
    const std::vector<cv::Point> &points,
    const float offsetX,
    const float offsetY)
{
    const int n = static_cast<int>(points.size());
    if (n == 0) return {};

    // Load points into a Nx2 cv::Mat (float)
    cv::Mat pts(n, 2, CV_32F);
    for (int i = 0; i < n; ++i) {
        pts.at<float>(i, 0) = static_cast<float>(points[i].x);
        pts.at<float>(i, 1) = static_cast<float>(points[i].y);
    }

    // Centroid
    cv::Mat centroid;
    cv::reduce(pts, centroid, 0, cv::REDUCE_AVG); // 1x2

    // Vectors from centroid to each point
    cv::Mat vectors(n, 2, CV_32F);
    for (int i = 0; i < n; ++i) {
        vectors.at<float>(i, 0) = pts.at<float>(i, 0) - centroid.at<float>(0, 0);
        vectors.at<float>(i, 1) = pts.at<float>(i, 1) - centroid.at<float>(0, 1);
    }

    // Normalize each row to unit length
    cv::Mat unitVectors(n, 2, CV_32F);
    for (int i = 0; i < n; ++i) {
        float dx = vectors.at<float>(i, 0);
        float dy = vectors.at<float>(i, 1);
        float norm = std::sqrt(dx * dx + dy * dy);
        if (norm < 1e-6f) {
            unitVectors.at<float>(i, 0) = 0.0f;
            unitVectors.at<float>(i, 1) = 0.0f;
        } else {
            unitVectors.at<float>(i, 0) = dx / norm;
            unitVectors.at<float>(i, 1) = dy / norm;
        }
    }

    // expanded = pts + unitVectors * offset
    std::vector<cv::Point> result;
    result.reserve(n);
    for (int i = 0; i < n; ++i) {
        const float x = pts.at<float>(i, 0) + unitVectors.at<float>(i, 0) * offsetX;
        const float y = pts.at<float>(i, 1) + unitVectors.at<float>(i, 1) * offsetY;
        result.emplace_back(static_cast<int>(std::round(x)), static_cast<int>(std::round(y)));
    }

    return result;
}

// ---------------------------- Center Point ----------------------------

cv::Point boundingBoxCenter(const std::vector<cv::Point>& corners) {
    cv::Rect bbox = cv::boundingRect(corners);
    return { bbox.x + bbox.width / 2, bbox.y + bbox.height / 2 };
}

// ---------------------------- Polygon Smoothing ----------------------------

std::vector<cv::Point> chaikin(const std::vector<cv::Point>& points, int iterations = 2) {
    if (points.size() < 3) return points;

    std::vector<cv::Point> result = points;

    for (int i = 0; i < iterations; ++i) {
        std::vector<cv::Point> next;
        const int n = result.size();
        next.reserve(n * 2);

        for (int j = 0; j < n; ++j) {
            const cv::Point& p0 = result[j];
            const cv::Point& p1 = result[(j + 1) % n];

            next.emplace_back( (3 * p0.x + p1.x) / 4, (3 * p0.y + p1.y) / 4 );
            next.emplace_back( (p0.x + 3 * p1.x) / 4, (p0.y + 3 * p1.y) / 4 );
        }

        result = std::move(next);
    }

    return result;
}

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
        if (const auto area = polyArea(inter); area > bestArea) {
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