#include "pipeline_config.h"

#include <algorithm>
#include <set>
#include <stdexcept>

#include "config_utils.h"

using json = nlohmann::json;
namespace fs = std::filesystem;

static const std::vector<std::string> ROOT_KEYS = {"device", "threads", "models", "landmarks"};
static const std::vector<std::string> MODEL_KEYS = {
    "name", "path", "device", "resize", "layout", "imgsz", "min_confidence", "nms_iou", "agnostic_nms",
    "max_det", "mask_threshold", "classes", "names", "labels", "label_prefix", "run_on", "crop_padding", "threads",
};
static const std::vector<std::string> LANDMARK_KEYS = {"path", "device", "run_on", "min_face_score", "threads"};

Device parseDevice(const std::string& s) {
    std::string v = s;
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return std::tolower(c); });
    if (v == "cpu") return {false, 0};
    if (v == "gpu" || v == "cuda") return {true, 0};
    if (v.rfind("cuda:", 0) == 0) {
        try {
            return {true, std::stoi(v.substr(5))};
        } catch (...) {}
    }
    throw std::invalid_argument("unknown device '" + s + "' (expected cpu, cuda or cuda:N)");
}

/** `threads`: a positive number or "auto" (returned as 0, resolved once every model is known). */
static int parseThreads(const json& j, const std::string& where) {
    if (j.is_string() && j.get<std::string>() == "auto") return 0;
    if (j.is_number_integer() && j.get<int>() >= 1) return j.get<int>();
    throw std::runtime_error((where.empty() ? "" : where + ".") + "threads must be a positive number or 'auto'");
}

static std::string resolvePath(const std::string& p, const fs::path& baseDir) {
    const fs::path path(p);
    return (path.is_absolute() ? path : baseDir / path).lexically_normal().string();
}

static std::vector<std::string> stringList(const json& j, const std::string& where) {
    std::vector<std::string> out;
    if (j.is_string()) {
        out.push_back(j.get<std::string>());
    } else if (j.is_array()) {
        for (const auto& item : j) {
            if (!item.is_string()) throw std::runtime_error(where + " must contain only labels");
            out.push_back(item.get<std::string>());
        }
    } else {
        throw std::runtime_error(where + " must be a label or a list of labels");
    }
    return out;
}

static ModelSpec parseModel(const json& j, const Device& defaultDevice, const fs::path& baseDir, const size_t index) {
    const std::string where = "models[" + std::to_string(index) + "]";
    if (!j.is_object()) throw std::runtime_error(where + " must be a mapping");
    if (!j.contains("path")) throw std::runtime_error(where + " is missing 'path'");
    warnUnknownKeys(j, MODEL_KEYS, where);

    ModelSpec m;
    m.path   = resolvePath(j["path"].get<std::string>(), baseDir);
    m.name   = j.value("name", fs::path(m.path).stem().string());
    m.device = j.contains("device") ? parseDevice(j["device"].get<std::string>()) : defaultDevice;
    const std::string here = "model '" + m.name + "'";
    m.device.threads = j.contains("threads") ? parseThreads(j["threads"], here) : defaultDevice.threads;

    auto& o = m.options;
    if (j.contains("resize"))         o.resize         = resizeModeFromString(j["resize"].get<std::string>());
    if (j.contains("layout"))         o.layout         = layoutFromString(j["layout"].get<std::string>());
    if (j.contains("imgsz"))          o.imgsz          = j["imgsz"].get<int>();
    if (j.contains("min_confidence")) o.min_confidence = j["min_confidence"].get<float>();
    if (j.contains("nms_iou"))        o.nms_iou        = j["nms_iou"].get<float>();
    if (j.contains("agnostic_nms"))   o.agnostic_nms   = j["agnostic_nms"].get<bool>();
    if (j.contains("max_det"))        o.max_det        = j["max_det"].get<int>();
    if (j.contains("mask_threshold")) o.mask_threshold = j["mask_threshold"].get<float>();
    if (j.contains("names"))          o.names          = stringList(j["names"], here + ".names");
    if (j.contains("label_prefix"))   o.label_prefix   = j["label_prefix"].get<std::string>();

    if (j.contains("classes")) {
        const auto& classes = j["classes"];
        if (!classes.is_array()) throw std::runtime_error(here + ".classes must be a list");
        for (const auto& c : classes) {
            if (c.is_number_integer()) o.classes.push_back(c.get<int>());
            else if (c.is_string())    o.class_names.push_back(c.get<std::string>());
            else throw std::runtime_error(here + ".classes must contain class names or ids");
        }
    }
    if (j.contains("labels")) {
        if (!j["labels"].is_object()) throw std::runtime_error(here + ".labels must map model names to labels");
        for (const auto& [from, to] : j["labels"].items()) o.label_map[from] = to.get<std::string>();
    }

    if (j.contains("run_on"))       m.run_on       = stringList(j["run_on"], here + ".run_on");
    if (j.contains("crop_padding")) m.crop_padding = j["crop_padding"].get<float>();
    if (m.crop_padding < 0.f) throw std::runtime_error(here + ".crop_padding must be >= 0");
    return m;
}

static LandmarkSpec parseLandmarks(const json& j, const Device& defaultDevice, const fs::path& baseDir) {
    if (!j.is_object()) throw std::runtime_error("landmarks must be a mapping");
    if (!j.contains("path")) throw std::runtime_error("landmarks is missing 'path'");
    if (!j.contains("run_on") || !j["run_on"].is_object() || j["run_on"].empty())
        throw std::runtime_error("landmarks.run_on must map face labels to eye labels, e.g. {FACE_MALE: EYES_MALE}");
    warnUnknownKeys(j, LANDMARK_KEYS, "landmarks");

    LandmarkSpec l;
    l.path   = resolvePath(j["path"].get<std::string>(), baseDir);
    l.device = j.contains("device") ? parseDevice(j["device"].get<std::string>()) : defaultDevice;
    l.device.threads = j.contains("threads") ? parseThreads(j["threads"], "landmarks") : defaultDevice.threads;
    for (const auto& [face, eye] : j["run_on"].items()) l.run_on[face] = eye.get<std::string>();
    l.min_face_score = j.value("min_face_score", l.min_face_score);
    return l;
}

PipelineConfig pipelineConfigFromJson(const json& root, const fs::path& baseDir) {
    if (!root.is_object()) throw std::runtime_error("the pipeline config must be a mapping");
    warnUnknownKeys(root, ROOT_KEYS, "the pipeline config");

    Device device = parseDevice(root.value("device", std::string("cpu")));
    device.threads = root.contains("threads") ? parseThreads(root["threads"], "") : 0;

    PipelineConfig config;
    if (root.contains("models")) {
        if (!root["models"].is_array()) throw std::runtime_error("models must be a list");
        for (size_t i = 0; i < root["models"].size(); ++i)
            config.models.push_back(parseModel(root["models"][i], device, baseDir, i));
    }
    if (root.contains("landmarks") && !root["landmarks"].is_null())
        config.landmarks = parseLandmarks(root["landmarks"], device, baseDir);

    if (config.models.empty()) throw std::runtime_error("the pipeline config has no models");

    // threads: auto -> the CPU models split the cores; a GPU model only runs the
    // few ops CUDA lacks on the CPU, so one thread is enough.
    std::vector<Device*> devices;
    for (auto& m : config.models) devices.push_back(&m.device);
    if (config.landmarks) devices.push_back(&config.landmarks->device);
    const int cpuSessions = static_cast<int>(std::count_if(devices.begin(), devices.end(),
                                                           [](const Device* d) { return !d->gpu; }));
    for (Device* d : devices)
        if (d->threads == 0) d->threads = d->gpu ? 1 : autoThreads(cpuSessions);

    std::set<std::string> names;
    for (const auto& m : config.models) {
        if (m.name == LANDMARKS_STAGE) throw std::runtime_error("model name 'landmarks' is reserved");
        if (!names.insert(m.name).second)
            throw std::runtime_error("two models are named '" + m.name + "'; give them different names");
    }
    return config;
}

PipelineConfig loadPipelineConfig(const std::string& path) {
    const auto base = fs::absolute(path).parent_path();
    return pipelineConfigFromJson(readConfigFile(path), base);
}
