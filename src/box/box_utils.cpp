#include "box_utils.h"

#include <random>
#include "../geometry/polygon.h"

// -------------------------------------- mergeBoxes --------------------------------------

void mergeBoxes(std::vector<Box> boxes, std::vector<Box>& result) {
    result.clear();
    if (boxes.empty()) return;

    // Each element is a group of boxes whose polygons all (transitively) intersect.
    std::vector<std::vector<Box>> groups;
    groups.push_back({ std::move(boxes.back()) });
    boxes.pop_back();

    for (auto& box : boxes) {
        std::vector<int> hits; // indices of groups that intersect with 'box'

        for (int i = 0; i < static_cast<int>(groups.size()); ++i)
            for (const auto& other : groups[i])
                if (polygonsIntersect(box.polygon, other.polygon)) {
                    hits.push_back(i);
                    break;
                }

        if (hits.empty()) {
            groups.push_back({ std::move(box) });
        } else if (hits.size() == 1) {
            groups[hits[0]].push_back(std::move(box));
        } else {
            // Merge all hit groups + box into one, keep non-hit groups untouched
            std::vector<Box> merged = { std::move(box) };
            std::vector<std::vector<Box>> remaining;
            for (int i = 0; i < static_cast<int>(groups.size()); ++i) {
                if (std::find(hits.begin(), hits.end(), i) != hits.end())
                    for (auto& b : groups[i])
                        merged.push_back(std::move(b));
                else
                    remaining.push_back(std::move(groups[i]));
            }
            remaining.push_back(std::move(merged));
            groups = std::move(remaining);
        }
    }

    // Collapse each group into one Box
    std::mt19937 rng(std::random_device{}());

    for (auto& group : groups) {
        if (group.empty()) continue;
        if (group.size() == 1) {
            result.push_back(std::move(group[0]));
            continue;
        }

        // Deterministic fields: pick extremes
        double start = std::numeric_limits<double>::max();
        double end   = std::numeric_limits<double>::lowest();
        float  score = std::numeric_limits<float>::lowest();

        for (const auto& b : group) {
            start = std::min(start, b.start);
            end   = std::max(end,   b.end);
            score = std::max(score, b.score);
        }

        // Random fields: uniform pick from group
        auto pick = [&](auto accessor) -> decltype(accessor(group[0])) {
            std::uniform_int_distribution<size_t> dist(0, group.size() - 1);
            return accessor(group[dist(rng)]);
        };

        auto censor_style    = pick([](const Box& b){ return b.censor_style; });
        auto label           = pick([](const Box& b){ return b.label; });
        auto overlay         = pick([](const Box& b){ return b.overlay; });
        auto overlay_config  = pick([](const Box& b){ return b.overlay_config; });
        auto border          = pick([](const Box& b){ return b.border; });
        auto inverse         = pick([](const Box& b){ return b.inverse; });
        auto censor_priority = pick([](const Box& b){ return b.censor_priority; });

        // Union all polygons in the group
        std::vector<cv::Point> polygon = group[0].polygon;
        for (size_t i = 1; i < group.size(); ++i)
            polygon = unionPolygons(polygon, group[i].polygon);

        result.push_back(Box{
            .start           = start,
            .end             = end,
            .censor_style    = censor_style,
            .label           = label,
            .overlay         = overlay,
            .overlay_config  = overlay_config,
            .border          = border,
            .inverse         = inverse,
            .polygon         = std::move(polygon),
            .score           = score,
            .censor_priority = censor_priority,
        });
    }
}
