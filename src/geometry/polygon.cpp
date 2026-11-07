#include "polygon.h"

#include <algorithm>
#include <cmath>

#include <clipper2/clipper.h>
#include <opencv2/imgproc.hpp>

using namespace Clipper2Lib;

namespace {

PathD toPathD(const Polygon& pts) {
    PathD path;
    path.reserve(pts.size());
    for (const auto& p : pts)
        path.emplace_back(static_cast<double>(p.x), static_cast<double>(p.y));
    return path;
}

Polygon fromPathD(const PathD& path) {
    Polygon out;
    out.reserve(path.size());
    for (const auto& p : path)
        out.emplace_back(static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y)));
    return out;
}

const PathD& largest(const PathsD& paths) {
    return *std::max_element(paths.begin(), paths.end(), [](const PathD& a, const PathD& b) {
        return std::abs(Area(a)) < std::abs(Area(b));
    });
}

} // namespace

double polygonArea(const Polygon& poly) {
    return std::abs(Area(toPathD(poly)));
}

bool polygonsIntersect(const Polygon& a, const Polygon& b) {
    if (a.empty() || b.empty()) return false;
    // Cheap rejection: polygons whose bounding rects don't overlap can't intersect.
    // boundingRect is inclusive of the max point, so touching shapes still go to Clipper.
    if ((cv::boundingRect(a) & cv::boundingRect(b)).empty()) return false;
    return !Intersect(PathsD{toPathD(a)}, PathsD{toPathD(b)}, FillRule::NonZero).empty();
}

Polygon intersectPolygons(const Polygon& a, const Polygon& b) {
    if (a.empty() || b.empty()) return {};
    const PathsD result = Intersect(PathsD{toPathD(a)}, PathsD{toPathD(b)}, FillRule::NonZero);
    if (result.empty()) return {};
    return fromPathD(largest(result));
}

Polygon unionPolygons(const Polygon& a, const Polygon& b) {
    const PathsD result = Union(PathsD{toPathD(a)}, PathsD{toPathD(b)}, FillRule::NonZero);
    if (result.empty()) return a;
    return fromPathD(largest(result));
}

Polygon scaleShape(const Polygon& points, const float scaleX, const float scaleY) {
    if (points.empty()) return {};

    const cv::Rect bbox = cv::boundingRect(points);
    const float cx = static_cast<float>(bbox.x) + static_cast<float>(bbox.width)  / 2.f;
    const float cy = static_cast<float>(bbox.y) + static_cast<float>(bbox.height) / 2.f;

    Polygon result;
    result.reserve(points.size());
    for (const auto& p : points)
        result.emplace_back(static_cast<int>(std::round(cx + (static_cast<float>(p.x) - cx) * scaleX)),
                            static_cast<int>(std::round(cy + (static_cast<float>(p.y) - cy) * scaleY)));
    return result;
}

Polygon chaikin(const Polygon& points, const int iterations) {
    if (points.size() < 3) return points;

    Polygon result = points;
    for (int i = 0; i < iterations; ++i) {
        Polygon next;
        const size_t n = result.size();
        next.reserve(n * 2);
        for (size_t j = 0; j < n; ++j) {
            const cv::Point& p0 = result[j];
            const cv::Point& p1 = result[(j + 1) % n];
            next.emplace_back((3 * p0.x + p1.x) / 4, (3 * p0.y + p1.y) / 4);
            next.emplace_back((p0.x + 3 * p1.x) / 4, (p0.y + 3 * p1.y) / 4);
        }
        result = std::move(next);
    }
    return result;
}
