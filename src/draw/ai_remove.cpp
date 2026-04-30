#include "ai_remove.h"

#include "../../libs/httplib.h"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

std::string generate_uuid_v4() {
    static std::mt19937 rng(std::random_device{}());
    static std::uniform_int_distribution<uint32_t> dist(0, 15);
    static std::uniform_int_distribution<uint32_t> dist8(8, 11);

    std::ostringstream ss;
    ss << std::hex;

    for (int i = 0; i < 8;  i++) ss << dist(rng);
    ss << '-';
    for (int i = 0; i < 4;  i++) ss << dist(rng);
    ss << "-4";  // version 4
    for (int i = 0; i < 3;  i++) ss << dist(rng);
    ss << '-';
    ss << dist8(rng);  // variant bits (8, 9, a, or b)
    for (int i = 0; i < 3;  i++) ss << dist(rng);
    ss << '-';
    for (int i = 0; i < 12; i++) ss << dist(rng);

    return ss.str();
}


cv::Mat createMask(int width, int height, const std::vector<cv::Point>& polygon)
{
    cv::Mat mask = cv::Mat::zeros(height, width, CV_8UC1);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    return mask;
}

// Encodes a cv::Mat as PNG and uploads it to ComfyUI.
// Returns the filename ComfyUI assigned to the upload.
std::string uploadImage(const cv::Mat& image,
                        const std::string& filename,
                        httplib::Client& client,
                        const std::string& imageType = "input")
{
    std::cout << "Uploading image '" << filename << "' to " << client.host() << ":" << client.port() << std::endl;
    std::vector<uchar> buffer;
    if (!cv::imencode(".png", image, buffer))
        throw std::runtime_error("Failed to encode image '" + filename + "' as PNG.");

    httplib::UploadFormDataItems items;
    items.push_back({"image",     std::string(buffer.begin(), buffer.end()), filename, "image/png"});
    items.push_back({"type",      imageType,  "", ""});
    items.push_back({"overwrite", "true",     "", ""});

    auto res = client.Post("/upload/image", items);
    if (!res || res->status != 200)
        throw std::runtime_error("Failed to upload image '" + filename + "' to ComfyUI.");

    auto parsed = json::parse(res->body.begin(), res->body.end());
    return parsed["name"].template get<std::string>();
}

// Returns the first workflow node whose _meta.title matches `title`.
json& findNodeByTitle(json& workflow, const std::string& title)
{
    for (auto& [key, node] : workflow.items()) {
        if (node.is_object() &&
            node.contains("_meta") &&
            node["_meta"].value("title", "") == title)
            return node;
    }
    throw std::runtime_error("No workflow node with title '" + title + "' found.");
}

// Submits the workflow to ComfyUI and returns the prompt_id.
std::string queuePrompt(const json& workflow, httplib::Client& client)
{
    json payload = {
        { "prompt",    workflow },
        { "client_id", "censorcore-client" }
    };

    auto res = client.Post("/prompt",
                           payload.dump(),
                           "application/json");

    if (!res || res->status != 200)
        throw std::runtime_error("Failed to queue ComfyUI prompt.");

    return json::parse(res->body)["prompt_id"].get<std::string>();
}

// Blocks until ComfyUI finishes executing prompt_id, then returns the history entry.
json pollUntilDone(const std::string& promptId,
                   httplib::Client& client,
                   std::chrono::milliseconds pollInterval = std::chrono::milliseconds(1000))
{
    const std::string url = "/history/" + promptId;
    while (true) {
        auto res = client.Get(url.c_str());
        if (!res || res->status != 200)
            throw std::runtime_error("Failed to poll ComfyUI history.");

        auto history = json::parse(res->body);
        if (history.contains(promptId))
            return history[promptId];

        std::this_thread::sleep_for(pollInterval);
    }
}

// Pulls the first image output from a history entry and returns it as a BGR cv::Mat.
cv::Mat fetchOutputImage(const json& historyEntry, httplib::Client& client)
{
    const auto& outputs = historyEntry.at("outputs");
    for (const auto& [nodeId, nodeOutput] : outputs.items()) {
        if (!nodeOutput.contains("images")) continue;
        for (const auto& imgInfo : nodeOutput["images"]) {
            std::string params = "?filename=" + imgInfo["filename"].get<std::string>()
                               + "&type=" + imgInfo.value("type", "output");

            const std::string subfolder = imgInfo.value("subfolder", "");
            if (!subfolder.empty())
                params += "&subfolder=" + subfolder;

            auto res = client.Get(("/view" + params).c_str());
            if (!res || res->status != 200)
                throw std::runtime_error("Failed to fetch output image from ComfyUI.");

            std::vector<uchar> buffer(res->body.begin(), res->body.end());
            cv::Mat image = cv::imdecode(buffer, cv::IMREAD_COLOR);
            if (image.empty())
                throw std::runtime_error("Failed to decode output image from ComfyUI.");
            return image;
        }
    }
    throw std::runtime_error("No image outputs found in ComfyUI history entry.");
}



// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void removeFeature(cv::Mat &image,
                   const std::vector<cv::Point> &polygon,
                   const std::string &host,
                   const int port,
                   const fs::path &workflowPath)
{
    // Parse base URL into host + optional path prefix for httplib
    // Assumes baseUrl is like "http://127.0.0.1:8188"
    httplib::Client client(host, port);
    client.set_connection_timeout(10);
    client.set_read_timeout(60);

    const int imgWidth  = image.cols;
    const int imgHeight = image.rows;

    const std::string uuid = generate_uuid_v4();

    // 1. Create mask
    const cv::Mat mask = createMask(imgWidth, imgHeight, polygon);

    // 2. Upload image and mask
    std::string imageName = uploadImage(image, uuid + ".png", client, "input");
    std::string maskName  = uploadImage(mask,  uuid + "_mask.png",  client, "input");

    // 3. Load and patch workflow
    json workflow = json::parse(
        std::string(std::istreambuf_iterator<char>(
            std::ifstream(workflowPath).rdbuf()), {})
    );
    findNodeByTitle(workflow, "IMAGE")["inputs"]["image"] = imageName;
    findNodeByTitle(workflow, "MASK")["inputs"]["image"]  = maskName;

    // 4. Queue and wait
    const std::string promptId = queuePrompt(workflow, client);
    const json historyEntry    = pollUntilDone(promptId, client);

    // 5. Fetch and return result
    image = fetchOutputImage(historyEntry, client);
}