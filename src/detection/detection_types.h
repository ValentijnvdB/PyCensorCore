#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>


#include <map>

struct Detection {
    std::string label;
    float score;
    std::array<float, 4> box; // [x, y, w, h] in original image space
    std::vector<std::vector<cv::Point>> polygons; // outline parts in image space; empty for detect-only models

    // Cascades and landmarks: the detection this one was found in.
    std::string parent_stage;       // stage (model) name of the parent; empty for whole-image detections
    int         parent = -1;        // index into that stage's detections
};

/** Detections per stage (model name, or "landmarks"). A stage that ran has an entry, even if empty. */
using StageDetections = std::map<std::string, std::vector<Detection>>;

struct Eye {
    std::vector<cv::Point> eyeShape;
    std::string label;
    float score = 0.f;  // score of the face the eyes were found in
};

struct DetectorOutput {
    std::vector<std::vector<float>> tensors; // one vector per output node
    std::vector<std::vector<int64_t>> shapes; // corresponding shapes
};

// -------------------------------- Eye Detection --------------------------------

struct FaceCrop {
    std::vector<float>    inputData;   // flat CHW float32, RGB [0,1]
    std::vector<int64_t>  inputShape;  // {1, 3, 112, 112}
    cv::Rect              faceRect;    // position in original image, for coord remapping
};
