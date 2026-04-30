#include <iostream>
#include <map>
#include <unordered_set>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/mat.hpp>

#include "censor.h"
#include "models/nudenet/nudenetV3.h"
#include "pipeline/nudenet/image_pipeline_v2.h"
#include "types/box.h"
#include "types/censor_config.h"

namespace fs = std::filesystem;

void visualizeAndSave(cv::Mat image, const std::vector<Detection>& detections, const std::string& outputPath) {
    // A simple map to keep colors consistent for labels
    std::map<std::string, cv::Scalar> colors;

    for (const auto& det : detections) {
        // Generate a random color if label is new
        if (colors.find(det.label) == colors.end()) {
            colors[det.label] = cv::Scalar(rand() % 255, rand() % 255, rand() % 255);
        }

        cv::Scalar color = colors[det.label];

        // det.box is [x, y, w, h]
        cv::Rect rect(
            static_cast<int>(det.box[0]),
            static_cast<int>(det.box[1]),
            static_cast<int>(det.box[2]),
            static_cast<int>(det.box[3])
        );

        // Draw the rectangle (thickness 3)
        cv::rectangle(image, rect, color, 3);

        // Prepare the label text: "LABEL 0.85"
        std::string labelText = det.label + " " + std::to_string(det.score).substr(0, 4);

        // Draw a small background box for the text to make it readable
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(labelText, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        cv::rectangle(image, cv::Point(rect.x, rect.y - textSize.height - 5),
                      cv::Point(rect.x + textSize.width, rect.y), color, cv::FILLED);

        // Write text on top
        cv::putText(image, labelText, cv::Point(rect.x, rect.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
    }

    cv::imwrite(outputPath, image);
    std::cout << "Saved results to " << outputPath << " (Total: " << detections.size() << " detections)" << std::endl;
}


std::vector<fs::path> getImages(const fs::path& directory) {
    static const std::unordered_set<std::string> imageExtensions = {
        ".jpg", ".jpeg", ".png"
    };

    std::vector<fs::path> images;

    for (const auto& entry : fs::directory_iterator(directory)) {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();

        // Normalize extension to lowercase for case-insensitive matching
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (imageExtensions.count(ext))
            images.push_back(entry.path());
    }

    return images;
}


void testRead(const std::vector<fs::path>& images) {
    auto start = std::chrono::steady_clock::now();
    for (const fs::path& image_path : images) {
        cv::imread(image_path.string());
    }
    auto end = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Reading all images took " << ms << " ms\n";
}


int main() {
    std::cout << "Hello world!" << std::endl;

    // start time
    auto start = std::chrono::steady_clock::now();

    const fs::path base_path = "./data";

    const fs::path INPUT_PATH = base_path / "uncensored";
    const fs::path OUTPUT_PATH = base_path / "censored";

    auto pipeline = ImagePipelineV2(4);
    pipeline.start();

    auto images = getImages(INPUT_PATH);

    auto config = loadCensorConfig("./default_censor_config.yml");

    std::vector<std::future<std::shared_ptr<Job>>> futures;

    // checkpoint 1 Init
    auto end = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "[S1] Initialization took " << ms << " ms\n";
    start = std::chrono::steady_clock::now();

    for (const fs::path& image_path : images) {
        const auto image = cv::imread(image_path.string());
        auto name = image_path.filename();
        auto job = std::shared_ptr<Job>(new Job{
            .input_path  = image_path,
            .size        = 1280,
            .output_path = OUTPUT_PATH / image_path.filename(),
            .config      = config
        });
        futures.emplace_back( pipeline.submit(job) );
    }

    // checkpoint 2 Creation
    end = std::chrono::steady_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "[S2] Creating the jobs took " << ms << " ms\n";
    start = std::chrono::steady_clock::now();

    int done = 0;
    int error = 0;
    for (auto &future : futures) {
        future.wait();
        auto job = future.get();

        if (job->success) {
            done++;
            // auto result = job->result;
            // if (result.has_value()) {
            //     auto r = result.value();
            //     auto features = r.features;
            //     fs::path output = base_path / "/debug/" / job->output_path->filename();
            //     visualizeAndSave(result->image, features, output);
            // }

        } else {
            error++;
        }
    }

    // checkpoint 3 Done
    end = std::chrono::steady_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "[S3] Completing jobs took " << ms << " ms\n";

    std::cout << "Success " << done << ", Error: " << error << std::endl;

    pipeline.stop();
    std::cout << "Done!" << std::endl;

    return 0;
}
