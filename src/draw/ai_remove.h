#ifndef CENSORCORE_AI_REMOVE_H
#define CENSORCORE_AI_REMOVE_H

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include <filesystem>
#include <string>

namespace fs = std::filesystem;
using json = nlohmann::json;

void removeFeature( cv::Mat& image,
                    const std::vector<cv::Point>& polygon,
                    const std::string& host,
                    int port,
                    const fs::path& workflowPath);

#endif //CENSORCORE_AI_REMOVE_H
