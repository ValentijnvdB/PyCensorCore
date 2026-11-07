#ifndef CENSORCORE_ED_POSTPROCESS_H
#define CENSORCORE_ED_POSTPROCESS_H

#include <opencv2/core.hpp>
#include "../../detection/detection_types.h"

/**
 * @brief Extracts an eye region shape from raw PFLD landmark output.
 *
 * Behaviour by detected eye count:
 *  - 2 eyes: returns a parallelogram spanning both eyes. Width and height are
 *            fixed fractions of faceRect, but vertical position is derived
 *            per-eye so the shape tilts naturally with head rotation.
 *  - 1 eye:  returns the raw bounding box of the detected cluster.
 *  - 0 eyes: returns an Eyes object with an empty eyeShape vector.
 *
 * @param raw        Raw PFLD output — expects tensors[0]
 *                   to be of shape [1, 136] (68 normalized xy pairs).
 * @param faceRect   The face crop's position in the original image, used
 *                   to remap normalized landmark coords to image space.
 * @param label      Label string forwarded to the Eyes result.
 * @param score      Score of the face, forwarded to the Eyes result.
 * @param wFraction  Canonical width of the eye box as a fraction of
 *                   faceRect.width (default: EYE_BOX_W_FRACTION = 0.80).
 * @param hFraction  Canonical height of the eye box as a fraction of
 *                   faceRect.height (default: EYE_BOX_H_FRACTION = 0.18).
 */
Eye postprocessED(
    const DetectorOutput& raw,
    const cv::Rect&       faceRect,
    const std::string&    label,
    float                 score,
    float                 wFraction = 0.80f,
    float                 hFraction = 0.18f);

#endif // CENSORCORE_ED_POSTPROCESS_H