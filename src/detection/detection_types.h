// gpu_types.h
#pragma once

#include <array>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>


struct Detection {
    std::string label;
    float score;
    std::array<float, 4> box; // [x, y, w, h] in original image space

};

struct Body {
    std::vector<cv::Point> bodyShape;
    float score;
};

struct Eye {
    std::vector<cv::Point> eyeShape;
    std::string label;
};

struct DetectorOutput {
    std::vector<std::vector<float>> tensors; // one vector per output node
    std::vector<std::vector<int64_t>> shapes; // corresponding shapes
};

// -------------------------------- NudeNet --------------------------------

struct NudeNetResult {
    std::optional<DetectorOutput> featuresRawOutput; // nullptr if there was an error
    std::optional<std::string> error;
};

struct NudeNetRequest {
    std::vector<float>   preppedImage;
    std::vector<int64_t> modelShape;
    std::promise<NudeNetResult> reply;
};


// -------------------------------- Human Detection --------------------------------

struct HDResult {
    std::optional<DetectorOutput> hdRawOutput; // nullptr if there was an error
    std::optional<std::string> error;
};

struct HDRequest {
    std::vector<float>   preppedImage;
    std::vector<int64_t> modelShape;
    std::promise<HDResult> reply;
};

// -------------------------------- Eye Detection --------------------------------

struct FaceCrop {
    std::vector<float>    inputData;   // flat CHW float32, RGB [0,1]
    std::vector<int64_t>  inputShape;  // {1, 3, 112, 112}
    cv::Rect              faceRect;    // position in original image, for coord remapping
};

struct EDResult {
    std::vector<DetectorOutput>   perFaceRawOutputs;
    std::optional<std::string>    error;  // set only on a fatal/session-level error
};

struct EDRequest {
    std::vector<FaceCrop>    faceCrops;  // all faces from one image
    std::promise<EDResult>   reply;
};




