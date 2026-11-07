#include "eye_detection.h"

#include <iostream>
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>




FaceCrop preprocessFaceCrop(const cv::Mat& faceCrop, const cv::Rect& faceRect) {
    cv::Mat blob;
    // blobFromImage handles resize, BGR→RGB, HWC→CHW, and [0,1] scaling in one call.
    cv::dnn::blobFromImage(
        faceCrop,
        blob,
        1.0 / 255.0,          // scale to [0, 1]
        cv::Size(112, 112),    // resize
        cv::Scalar(),          // no mean subtraction
        true,                  // swapRB: BGR → RGB
        false                  // no crop
    );

    // blob is CV_32F with shape [1, 3, 112, 112] — copy into a flat vector.
    const size_t count = blob.total();
    std::vector<float> inputData(
        reinterpret_cast<float*>(blob.data),
        reinterpret_cast<float*>(blob.data) + count);

    return FaceCrop{
        .inputData  = std::move(inputData),
        .inputShape = {1, 3, 112, 112},
        .faceRect   = faceRect,
    };
}
