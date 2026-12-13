#include "inverse.h"

#include <stdexcept>
#include <opencv2/imgproc.hpp>

#include "custom_style.h"


// -------------------------------- Helpers --------------------------------

/**
 * The regions to keep: each box polygon's bounding rect (clipped to the image)
 * together with a copy of the original pixels under it.
 *
 * Censoring the whole image and restoring these small regions afterwards is
 * cheaper than building a full-frame layer and copying everything outside a
 * full-frame (inverted) mask, which is what this used to do.
 */
struct KeptRegion {
    cv::Rect rect;
    cv::Mat original;   // image(rect) before censoring
    cv::Mat mask;       // CV_8UC1, rect-sized, 255 inside the polygon
};

static std::vector<KeptRegion> saveKeptRegions(const cv::Mat& image, const std::vector<const Box*>& boxes)
{
    const cv::Rect bounds(0, 0, image.cols, image.rows);
    std::vector<KeptRegion> regions;
    regions.reserve(boxes.size());

    for (const Box* box : boxes) {
        if (box->polygon.empty()) continue;
        const cv::Rect rect = cv::boundingRect(box->polygon) & bounds;
        if (rect.empty()) continue;

        KeptRegion r{rect, image(rect).clone(), cv::Mat::zeros(rect.size(), CV_8UC1)};
        // fillPoly expects an array of point arrays; the offset shifts it into the rect
        const cv::Point* pts = box->polygon.data();
        const int npts = static_cast<int>(box->polygon.size());
        cv::fillPoly(r.mask, &pts, &npts, 1, cv::Scalar(255), cv::LINE_8, 0, -rect.tl());
        regions.push_back(std::move(r));
    }
    return regions;
}

/// Put the original pixels inside the polygons back. Overlapping regions are
/// fine: every region restores from the untouched original.
static void restoreKeptRegions(cv::Mat& image, const std::vector<KeptRegion>& regions)
{
    for (const KeptRegion& r : regions) {
        cv::Mat roi = image(r.rect);
        r.original.copyTo(roi, r.mask);
    }
}


// -------------------------------- Censor variants --------------------------------

static void applyInverseBar(cv::Mat& image, const cv::Scalar& color)
{
    image.setTo(color);
}

static void applyInverseBlur(cv::Mat& image, int blurStrength)
{
    if (blurStrength % 2 == 0)
        ++blurStrength;
    blurStrength = std::max(1, blurStrength);

    cv::Mat blurred;
    cv::blur(image, blurred, cv::Size(blurStrength, blurStrength));
    blurred.copyTo(image);
}

static void applyInversePixelate(cv::Mat& image, int factor)
{
    if (factor <= 1)
        return;

    const cv::Size orig = image.size();
    const cv::Size small(std::max(1, orig.width / factor), std::max(1, orig.height / factor));

    cv::Mat downscaled;
    cv::resize(image, downscaled, small, 0, 0, cv::INTER_LINEAR);
    // Same size and type as `image`, so this writes in place
    cv::resize(downscaled, image, orig, 0, 0, cv::INTER_NEAREST);
}


// -------------------------------- Public API --------------------------------

void applyInverseCensorImage(cv::Mat& image, const std::vector<const Box*>& boxes, const CensorConfig& config)
{
    if (image.empty()) return;

    const std::vector<KeptRegion> regions = saveKeptRegions(image, boxes);

    std::visit([&](const auto& style) {
        using T = std::decay_t<decltype(style)>;

        if constexpr (std::is_same_v<T, CsBar>) {
            applyInverseBar(image, style.color);
        } else if constexpr (std::is_same_v<T, CsBlur>) {
            applyInverseBlur(image, style.strength);
        } else if constexpr (std::is_same_v<T, CsPixel>) {
            applyInversePixelate(image, style.factor);
        } else if constexpr (std::is_same_v<T, CsCustom>) {
            customInverseCensor(image, style);
        } else {
            throw std::runtime_error(
                "Unknown inverse_censor_style in inverseCensorImage. "
                "Only CsBar, CsBlur, and CsPixel are supported.");
        }
    }, config.inverse_censor_style);

    restoreKeptRegions(image, regions);
}
