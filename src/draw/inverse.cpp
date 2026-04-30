#include "inverse.h"

#include <stdexcept>
#include <opencv2/imgproc.hpp>


// -------------------------------- Helpers --------------------------------

/**
 * Build a binary mask (CV_8UC1, 255 inside polygons, 0 outside)
 * from the polygons of the given boxes.
 */
static cv::Mat buildPolygonMask(const cv::Size& size, const std::vector<Box>& boxes)
{
    cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);
    for (const Box& box : boxes) {
        if (box.polygon.empty()) continue;
        // fillPoly expects an array of point arrays
        const cv::Point* pts = box.polygon.data();
        int npts = static_cast<int>(box.polygon.size());
        cv::fillPoly(mask, &pts, &npts, 1, cv::Scalar(255));
    }
    return mask;
}

/**
 * Apply the censored layer to `image` in-place:
 * pixels OUTSIDE the mask are replaced with the corresponding pixel from `censored`.
 */
static void applyOutsideMask(cv::Mat& image, const cv::Mat& censored, const cv::Mat& mask)
{
    // Where mask == 0 (outside polygons), copy from censored
    censored.copyTo(image, ~mask);
}


// -------------------------------- Censor variants --------------------------------

static void applyInverseBar(cv::Mat& image, const cv::Mat& mask, const cv::Scalar& color)
{
    // Fill a solid-color layer everywhere outside the mask
    cv::Mat colorLayer(image.size(), image.type(), color);
    applyOutsideMask(image, colorLayer, mask);
}

static void applyInverseBlur(cv::Mat& image, const cv::Mat& mask, int blurStrength)
{
    if (blurStrength % 2 == 0)
        ++blurStrength;

    cv::Mat blurred;
    cv::blur(image, blurred, cv::Size(blurStrength, blurStrength));
    applyOutsideMask(image, blurred, mask);
}

static void applyInversePixelate(cv::Mat& image, const cv::Mat& mask, int factor)
{
    const cv::Size orig = image.size();
    const cv::Size small(orig.width / factor, orig.height / factor);

    cv::Mat downscaled, pixelated;
    cv::resize(image, downscaled, small, 0, 0, cv::INTER_LINEAR);
    cv::resize(downscaled, pixelated, orig, 0, 0, cv::INTER_NEAREST);

    applyOutsideMask(image, pixelated, mask);
}


// -------------------------------- Public API --------------------------------

void applyInverseCensorImage(cv::Mat& image, const std::vector<Box>& boxes, const CensorConfig& config)
{
    const cv::Mat mask = buildPolygonMask(image.size(), boxes);

    std::visit([&](const auto& style) {
        using T = std::decay_t<decltype(style)>;

        if constexpr (std::is_same_v<T, CsBar>) {
            applyInverseBar(image, mask, style.color);
        } else if constexpr (std::is_same_v<T, CsBlur>) {
            applyInverseBlur(image, mask, style.strength);
        } else if constexpr (std::is_same_v<T, CsPixel>) {
            applyInversePixelate(image, mask, style.factor);
        } else {
            throw std::runtime_error(
                "Unknown inverse_censor_style in inverseCensorImage. "
                "Only CsBar, CsBlur, and CsPixel are supported.");
        }
    }, config.inverse_censor_style);
}
