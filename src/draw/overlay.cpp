#include "overlay.h"

#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/core/utility.hpp>

#include "../config/censor_config.h"

// -------------------------------- Polygon helpers --------------------------------

static cv::Point2f polygonCentroid(const std::vector<cv::Point>& polygon) {
    float cx = 0, cy = 0;
    for (const auto& p : polygon) {
        cx += p.x;
        cy += p.y;
    }
    cx /= polygon.size();
    cy /= polygon.size();
    return {cx, cy};
}

struct Bounds { int minX, minY, maxX, maxY; };

static Bounds polygonBounds(const std::vector<cv::Point>& polygon) {
    int minX = polygon[0].x, minY = polygon[0].y;
    int maxX = polygon[0].x, maxY = polygon[0].y;
    for (const auto& p : polygon) {
        minX = std::min(minX, p.x);
        minY = std::min(minY, p.y);
        maxX = std::max(maxX, p.x);
        maxY = std::max(maxY, p.y);
    }
    return {minX, minY, maxX, maxY};
}

// -------------------------------- Random helpers --------------------------------

static float randomUniform(float lo, float hi) {
    static std::mt19937 rng{std::random_device{}()};
    return std::uniform_real_distribution<float>{lo, hi}(rng);
}

// -------------------------------- Apply functions --------------------------------

void applyTextOverlay(cv::Mat &image, const std::variant<OvText, OvSticker>& config,
    const std::string& text, const std::vector<cv::Point>& polygon)
{
    if (!std::holds_alternative<OvText>(config))
        return;

    const auto& ovConfig = std::get<OvText>(config);

    if (ovConfig.values.empty())
        return;

    const auto centroid = polygonCentroid(polygon);
    const int centerX = static_cast<int>(centroid.x);
    const int centerY = static_cast<int>(centroid.y);
    const float angle = randomUniform(-15.0f, 15.0f);

    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, ovConfig.font, ovConfig.font_scale, ovConfig.thickness, &baseline);
    const int textWidth  = textSize.width;
    const int textHeight = textSize.height;

    // Draw text onto a temporary mask
    cv::Mat textMask = cv::Mat::zeros(textHeight + 20, textWidth + 20, CV_8UC3);
    cv::putText(textMask, text,
                cv::Point(10, textHeight + 10),
                ovConfig.font,
                ovConfig.font_scale,
                ovConfig.color,
                ovConfig.thickness,
                cv::LINE_AA);

    // Rotate the mask
    const cv::Point2f maskCenter(textMask.cols / 2.0f, textMask.rows / 2.0f);
    cv::Mat rotMat = cv::getRotationMatrix2D(maskCenter, angle, 1.0);
    cv::Mat rotatedText;
    cv::warpAffine(textMask, rotatedText, rotMat, textMask.size(),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT);

    // Compute placement offsets
    const int xOffset = centerX - textMask.cols / 2;
    const int yOffset = centerY - textMask.rows / 2;

    // Clip to image bounds
    const int x0 = std::max(0, xOffset);
    const int y0 = std::max(0, yOffset);
    const int x1 = std::min(image.cols, xOffset + rotatedText.cols);
    const int y1 = std::min(image.rows, yOffset + rotatedText.rows);

    if (x0 >= x1 || y0 >= y1)
        return;

    // Composite: copy non-black pixels from rotatedText onto image
    cv::Mat roiDst  = image(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    cv::Mat roiSrc  = rotatedText(cv::Rect(x0 - xOffset, y0 - yOffset, x1 - x0, y1 - y0));
    cv::Mat mask;
    cv::cvtColor(roiSrc, mask, cv::COLOR_BGR2GRAY);
    roiSrc.copyTo(roiDst, mask);
}


// -------------------------------- Sticker cache --------------------------------

namespace {

/// A decoded sticker. `alpha` is empty when the file has no alpha channel.
struct Sticker {
    cv::Mat bgr;
    cv::Mat alpha;
};

/**
 * Decode each sticker file once. Videos draw the same sticker on every frame,
 * so reading it from disk per box per frame dominated the overlay cost.
 * Failed reads are cached too (as nullptr) so a missing file is not retried
 * every frame.
 */
std::shared_ptr<const Sticker> loadSticker(const std::string& path) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<const Sticker>> cache;

    {
        std::lock_guard lock(mutex);
        if (const auto it = cache.find(path); it != cache.end())
            return it->second;
    }

    // Decode outside the lock; a concurrent decode of the same file is harmless.
    std::shared_ptr<const Sticker> sticker;
    if (const cv::Mat image = cv::imread(path, cv::IMREAD_UNCHANGED); !image.empty()) {
        auto s = std::make_shared<Sticker>();
        if (image.channels() == 4) {
            s->bgr.create(image.size(), CV_MAKETYPE(image.depth(), 3));
            cv::mixChannels(image, s->bgr, {0, 0, 1, 1, 2, 2});
            cv::extractChannel(image, s->alpha, 3);
        } else {
            s->bgr = image;
        }
        sticker = std::move(s);
    }

    std::lock_guard lock(mutex);
    return cache.try_emplace(path, std::move(sticker)).first->second;
}

} // namespace


void applyStickerOverlayAlpha(cv::Mat &image,
                              const cv::Mat &stickerResized,
                              const cv::Mat &alphaResized,
                              int xOffset, int yOffset,
                              int newW, int newH) {
    // Clip to image bounds
    const int x0 = std::max(0, xOffset);
    const int y0 = std::max(0, yOffset);
    const int x1 = std::min(image.cols, xOffset + newW);
    const int y1 = std::min(image.rows, yOffset + newH);

    if (x0 >= x1 || y0 >= y1)
        return;

    const int sx = x0 - xOffset;
    const int sy = y0 - yOffset;
    const int w  = x1 - x0;
    const int h  = y1 - y0;

    cv::Mat roi              = image(cv::Rect(x0, y0, w, h));
    const cv::Mat stickerRoi = stickerResized(cv::Rect(sx, sy, w, h));
    const cv::Mat alphaRoi   = alphaResized(cv::Rect(sx, sy, w, h));

    if (roi.type() != CV_8UC3 || stickerRoi.type() != CV_8UC3 || alphaRoi.type() != CV_8UC1)
        return;

    // dst = (a * src + (255 - a) * dst) / 255, rounded, in one integer pass.
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            uchar*       d = roi.ptr<uchar>(y);
            const uchar* s = stickerRoi.ptr<uchar>(y);
            const uchar* a = alphaRoi.ptr<uchar>(y);
            for (int x = 0; x < w; ++x, d += 3, s += 3) {
                const int ai = a[x];
                if (ai == 0) continue;
                if (ai == 255) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; continue; }
                const int bi = 255 - ai;
                for (int c = 0; c < 3; ++c) {
                    const int v = ai * s[c] + bi * d[c] + 127;
                    d[c] = static_cast<uchar>((v + (v >> 8) + 1) >> 8);   // == v / 255 for v < 65536
                }
            }
        }
    });
}


void applyStickerOverlay(cv::Mat &image, const std::variant<OvText, OvSticker>& config,
    const std::string& sticker_path, const std::vector<cv::Point>& polygon) {
    if (!std::holds_alternative<OvSticker>(config) || polygon.empty())
        return;

    const auto sticker = loadSticker(sticker_path);
    if (!sticker)
        return;

    const auto [minX, minY, maxX, maxY] = polygonBounds(polygon);
    const int box_width  = maxX - minX;
    const int box_height = maxY - minY;

    const int sticker_h = sticker->bgr.rows;
    const int sticker_w = sticker->bgr.cols;
    const float aspect = static_cast<float>(sticker_w) / sticker_h;

    int new_w, new_h;
    if (static_cast<float>(box_width) / sticker_w < static_cast<float>(box_height) / sticker_h) {
        new_w = box_width;
        new_h = static_cast<int>(new_w / aspect);
    } else {
        new_h = box_height;
        new_w = static_cast<int>(new_h * aspect);
    }

    if (new_w <= 0 || new_h <= 0)
        return;

    const int x_offset = minX + (box_width  - new_w) / 2;
    const int y_offset = minY + (box_height - new_h) / 2;

    cv::Mat bgrResized;
    cv::resize(sticker->bgr, bgrResized, {new_w, new_h}, 0, 0, cv::INTER_LINEAR);

    if (!sticker->alpha.empty()) {
        cv::Mat alphaResized;
        cv::resize(sticker->alpha, alphaResized, {new_w, new_h}, 0, 0, cv::INTER_LINEAR);
        applyStickerOverlayAlpha(image, bgrResized, alphaResized, x_offset, y_offset, new_w, new_h);
    } else {
        // Clip to image bounds
        const int x0 = std::max(0, x_offset);
        const int y0 = std::max(0, y_offset);
        const int x1 = std::min(image.cols, x_offset + new_w);
        const int y1 = std::min(image.rows, y_offset + new_h);

        if (x0 < x1 && y0 < y1) {
            bgrResized(cv::Rect(x0 - x_offset, y0 - y_offset, x1 - x0, y1 - y0))
                .copyTo(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)));
        }
    }
}


void applyOverlay(cv::Mat &image, const Box &box) {
    if (box.overlay.empty())
        return;

    if (!box.overlay_config.has_value())
        return;

    const auto config = box.overlay_config.value();

    if (std::holds_alternative<OvText>(config))
        applyTextOverlay(image, config, box.overlay, box.polygon);

    else if (std::holds_alternative<OvSticker>(config))
        applyStickerOverlay(image, config, box.overlay, box.polygon);

}
