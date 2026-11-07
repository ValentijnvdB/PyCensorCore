#include "watermark.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

#include <opencv2/imgproc.hpp>

namespace {

/// A rendered watermark: the text patch, its mask and where it goes on the image.
struct Watermark {
    cv::Mat patch;
    cv::Mat mask;
    cv::Point pos;
};

/**
 * Render the text patch for an image of `size`. Returns nullptr when it does not fit.
 */
std::shared_ptr<const Watermark> renderWatermark(const cv::Size size, const std::string &text, const int index, double factor) {
    int baseline = 0;
    const cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_COMPLEX, 1, 2, &baseline);

    const int maskWidth  = textSize.width + 20;
    const int maskHeight = textSize.height + 20;

    // Available space at this index slot
    constexpr int posX = 0;
    const int availableWidth  = size.width - posX;
    const int availableHeight = size.height - (20*index);

    // Compute the maximum factor that fits, and reduce if needed
    const double maxFactor = std::min(
        static_cast<double>(availableWidth)  / maskWidth,
        static_cast<double>(availableHeight) / maskHeight
    );
    if (maxFactor <= 0) return nullptr; // no space at all
    if (factor > maxFactor) factor = maxFactor;

    cv::Mat textMask = cv::Mat::zeros(maskHeight, maskWidth, CV_8UC3);
    cv::putText(textMask, text,
                cv::Point(10, textSize.height+10),
                cv::FONT_HERSHEY_COMPLEX,
                1,
                {0, 0, 255},
                2,
                cv::LINE_AA);

    auto wm = std::make_shared<Watermark>();
    cv::resize(textMask, wm->patch, cv::Size(), factor, factor);
    if (wm->patch.empty()) return nullptr;

    const int posY = size.height - (20*index) - wm->patch.rows;
    if (posY < 0 || wm->patch.cols > size.width) return nullptr;
    wm->pos = {posX, posY};

    cv::cvtColor(wm->patch, wm->mask, cv::COLOR_BGR2GRAY);
    cv::threshold(wm->mask, wm->mask, 1, 255, cv::THRESH_BINARY);
    return wm;
}

/**
 * The rendered patch only depends on the image size, so render it once per size.
 * Videos draw it on every frame; batches mostly share a few sizes.
 */
void annotate_image(cv::Mat &image, const std::string &text, const int index = 0, const double factor = 0.5) {
    using Key = std::tuple<int, int, std::string, int, double>;
    static std::mutex mutex;
    static std::map<Key, std::shared_ptr<const Watermark>> cache;
    constexpr size_t MAX_CACHED = 64;

    const Key key{image.cols, image.rows, text, index, factor};
    std::shared_ptr<const Watermark> wm;
    {
        std::lock_guard lock(mutex);
        if (const auto it = cache.find(key); it != cache.end()) {
            wm = it->second;
        } else {
            wm = renderWatermark(image.size(), text, index, factor);
            if (cache.size() >= MAX_CACHED) cache.clear();
            cache.emplace(key, wm);
        }
    }
    if (!wm) return;

    wm->patch.copyTo(image(cv::Rect(wm->pos, wm->patch.size())), wm->mask);
}

} // namespace


void applyWatermark(cv::Mat &image) {
    annotate_image(image, "Censored using CensorTool", 0, 0.6);
}
