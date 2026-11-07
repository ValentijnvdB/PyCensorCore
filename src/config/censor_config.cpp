#include "censor_config.h"

#include <yaml-cpp/yaml.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using json = nlohmann::json;

// -------------------------------------- Logging helpers --------------------------------------

static void logWarning(const std::string& msg) {
    std::cerr << "[CensorConfigLoader] WARNING: " << msg << "\n";
}

//-------------------------------------- YAML -> JSON conversion --------------------------------------

static json yamlToJson(const YAML::Node& node) {
    switch (node.Type()) {
        case YAML::NodeType::Map: {
            json obj = json::object();
            for (const auto& kv : node)
                obj[kv.first.as<std::string>()] = yamlToJson(kv.second);
            return obj;
        }
        case YAML::NodeType::Sequence: {
            json arr = json::array();
            for (const auto& item : node)
                arr.push_back(yamlToJson(item));
            return arr;
        }
        case YAML::NodeType::Scalar: {
            // Try to preserve types
            try { return node.as<bool>(); }   catch (...) {}
            try { return node.as<int>(); }    catch (...) {}
            try { return node.as<double>(); } catch (...) {}
            return node.as<std::string>();
        }
        case YAML::NodeType::Null:
        default:
            return nullptr;
    }
}

// -------------------------------------- Unknown-key detection --------------------------------------
// A misspelled key (e.g. `min_prob` for `min_probability`) used to be ignored
// silently, leaving the default in effect. Warn and suggest the likely key.

static size_t editDistance(const std::string& a, const std::string& b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1] ? 1 : 0)});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

static void warnUnknownKeys(const json& j, const std::vector<std::string>& known, const std::string& where) {
    if (!j.is_object()) return;
    for (const auto& [key, _] : j.items()) {
        if (std::find(known.begin(), known.end(), key) != known.end()) continue;

        std::string suggestion;
        size_t best = 3;  // only suggest close matches
        for (const auto& k : known) {
            const bool related = k.find(key) != std::string::npos || key.find(k) != std::string::npos;
            const size_t d = related ? 0 : editDistance(key, k);
            if (d < best) { best = d; suggestion = k; }
        }
        logWarning("Unknown key '" + key + "' in " + where + " is ignored" +
                   (suggestion.empty() ? "." : " (did you mean '" + suggestion + "'?)."));
    }
}

static const std::vector<std::string> ROOT_KEYS = {
    "features_to_censor", "default_censor_config", "feature_overrides",
    "merge_overlapping_censor_boxes", "merge_overlapping_borders", "enable_overlays",
    "force_inverse_censor", "inverse_censor_style", "enable_watermark",
    "body_conf_threshold", "body_seg_override", "stickers_dir",
};
static const std::vector<std::string> CENSOR_BOX_KEYS = {
    "censor_style", "overlay", "shape", "border", "width_area_safety", "height_area_safety",
    "time_safety", "min_probability", "inverse", "intersect_human",
};

// -------------------------------------- Forward declarations --------------------------------------

static cv::Scalar             parseColor(const json& j);
static Shape                  parseShape(const std::string &s);
static CensorStyle            parseCensorStyle(const json& j, const std::string& where);
static std::optional<Overlay> parseOverlay(const json& j, const std::string& where);
static std::optional<Border>  parseBorder(const json& j, const std::string& where);
static CensorBox              parseCensorBox(const json& j, const std::string& where);
static CensorBox              mergeCensorBox(const CensorBox& base, const json& overrides, const std::string& where);

// -------------------------------------- Helpers --------------------------------------

float getMinProbability(const std::map<std::string, CensorBox>& map) {
    if (map.empty()) return 1.0f;

    float min = std::numeric_limits<float>::max();
    for (const auto& [key, value] : map) {
        if (value.min_probability < min) {
            min = value.min_probability;
        }
    }
    return min;
}

bool anyRequireBodySeg(const std::map<std::string, CensorBox>& map) {
    if (map.empty()) return false;

    for (const auto& [key, value] : map) {
        if (value.intersect_human) {
            return true;
        }
    }
    return false;
}

static cv::Scalar parseColor(const json& j) {
    if (!j.is_array() || j.size() < 3) {
        logWarning("Invalid or missing color, defaulting to black.");
        return {0, 0, 0, 255};
    }
    double r = j[0].get<double>();
    double g = j[1].get<double>();
    double b = j[2].get<double>();
    double a = j.size() >= 4 ? j[3].get<double>() : 255.0;
    return {b, g, r, a};
}

static Shape parseShape(const std::string &s) {
    std::string shape = s;
    std::transform(shape.begin(), shape.end(), shape.begin(), toupper);
    if (shape == "ELLIPSE")   return ELLIPSE;
    if (shape == "CIRCLE")    return CIRCLE;
    if (shape == "RECTANGLE") return RECTANGLE;
    if (shape != "DEFAULT")
        logWarning("Unknown shape '" + shape + "', defaulting to DEFAULT.");
    return DEFAULT;
}

static CensorStyle parseCensorStyle(const json& j, const std::string& where) {
    if (!j.contains("type")) {
        logWarning("Missing censor_style type, defaulting to blur(15).");
        return CsBlur{15};
    }

    const auto type = j["type"].get<std::string>();
    const std::string here = where + " (type '" + type + "')";

    if (type == "blur") warnUnknownKeys(j, {"type", "strength"}, here);
    if (type == "pixel") warnUnknownKeys(j, {"type", "factor"}, here);
    if (type == "bar" || type == "debug") warnUnknownKeys(j, {"type", "color"}, here);
    if (type == "ai_remove") warnUnknownKeys(j, {"type", "comfy_host", "comfy_port", "comfy_workflow"}, here);

    if (type == "blur")
        return CsBlur{ j.value("strength", 15) };

    if (type == "pixel")
        return CsPixel{ j.value("factor", 10) };

    if (type == "bar")
        return CsBar{ parseColor(j.value("color", json::array())) };

    if (type == "ai_remove") {
        if (!j.contains("comfy_host") || !j.contains("comfy_port") || !j.contains("comfy_workflow"))
            throw std::runtime_error("censor_style 'ai_remove' requires 'comfy_host', 'comfy_port' and 'comfy_workflow'.");
        return CsAIRemove{
            j["comfy_host"].get<std::string>(),
            j.value("comfy_port", 8188),
            j["comfy_workflow"].get<std::string>()
        };
    }

    if (type == "debug")
        return CsDebug{ parseColor(j.value("color", json::array())) };

    logWarning("Unknown censor_style type '" + type + "', defaulting to blur(15).");
    return CsBlur{15};
}

static std::optional<Overlay> parseOverlay(const json& j, const std::string& where) {
    if (j.is_null() || !j.contains("type"))
        return std::nullopt;

    const auto type = j["type"].get<std::string>();

    if (type == "text") {
        warnUnknownKeys(j, {"type", "values", "probability", "color", "thickness", "font_scale", "font"}, where);
        OvText ov;
        ov.probability = j.value("probability", 1.0f);
        ov.color       = parseColor(j.value("color", json::array()));
        ov.thickness   = j.value("thickness", 1);
        ov.font_scale  = j.value("font_scale", 1.0f);
        ov.font        = j.value("font", 0);
        if (j.contains("values") && j["values"].is_array())
            for (const auto& v : j["values"])
                ov.values.push_back(v.get<std::string>());
        return ov;
    }

    if (type == "sticker") {
        warnUnknownKeys(j, {"type", "probability", "categories"}, where);
        OvSticker ov;
        ov.probability = j.value("probability", 1.0f);
        if (j.contains("categories") && j["categories"].is_array())
            for (const auto& c : j["categories"])
                ov.categories.push_back(c.get<std::string>());
        return ov;
    }

    logWarning("Unknown overlay type '" + type + "', skipping overlay.");
    return std::nullopt;
}

static std::optional<Border> parseBorder(const json& j, const std::string& where) {
    if (j.is_null()) return std::nullopt;
    warnUnknownKeys(j, {"color", "thickness"}, where);
    return Border{
        .color     = parseColor(j.value("color", json::array())),
        .thickness = j.value("thickness", 1),
    };
}

static CensorBox parseCensorBox(const json& j, const std::string& where) {
    if (!j.contains("censor_style"))
        throw std::runtime_error(where + " is missing required key 'censor_style'.");
    warnUnknownKeys(j, CENSOR_BOX_KEYS, where);

    return CensorBox{
        .style               = parseCensorStyle(j["censor_style"], where + ".censor_style"),
        .overlay             = j.contains("overlay") ? parseOverlay(j["overlay"], where + ".overlay") : std::nullopt,
        .shape               = parseShape(j.value("shape", "DEFAULT")),
        .border              = j.contains("border")  ? parseBorder(j["border"], where + ".border")   : std::nullopt,
        .width_area_safety   = j.value("width_area_safety",  0.0f),
        .height_area_safety  = j.value("height_area_safety", 0.0f),
        .time_safety         = j.value("time_safety",        0.0f),
        .min_probability     = j.value("min_probability",    0.5f),
        .inverse             = j.value("inverse",            false),
        .intersect_human     = j.value("intersect_human",    false),
    };
}

static CensorBox mergeCensorBox(const CensorBox& base, const json& overrides, const std::string& where) {
    warnUnknownKeys(overrides, CENSOR_BOX_KEYS, where);
    CensorBox out = base;
    if (overrides.contains("censor_style"))       out.style               = parseCensorStyle(overrides["censor_style"], where + ".censor_style");
    if (overrides.contains("overlay"))            out.overlay             = parseOverlay(overrides["overlay"], where + ".overlay");
    if (overrides.contains("border"))             out.border              = parseBorder(overrides["border"], where + ".border");
    if (overrides.contains("shape"))              out.shape               = parseShape(overrides["shape"].get<std::string>());
    if (overrides.contains("width_area_safety"))  out.width_area_safety   = overrides["width_area_safety"].get<float>();
    if (overrides.contains("height_area_safety")) out.height_area_safety  = overrides["height_area_safety"].get<float>();
    if (overrides.contains("time_safety"))        out.time_safety         = overrides["time_safety"].get<float>();
    if (overrides.contains("min_probability"))    out.min_probability     = overrides["min_probability"].get<float>();
    if (overrides.contains("inverse"))            out.inverse             = overrides["inverse"].get<bool>();
    if (overrides.contains("intersect_human"))    out.intersect_human     = overrides["intersect_human"].get<bool>();
    return out;
}

// -------------------------------------- Public API --------------------------------------

CensorConfig censorConfigFromJson(const json& root) {
    if (!root.contains("default_censor_config"))
        throw std::runtime_error("Missing required key: default_censor_config");
    if (!root.contains("features_to_censor"))
        throw std::runtime_error("Missing required key: features_to_censor");

    warnUnknownKeys(root, ROOT_KEYS, "the censor config");
    const CensorBox defaultBox = parseCensorBox(root["default_censor_config"], "default_censor_config");

    std::map<std::string, CensorBox> featuresToCensor;
    for (const auto& feature : root["features_to_censor"]) {
        const auto name = feature.get<std::string>();
        if (root.contains("feature_overrides") && root["feature_overrides"].contains(name))
            featuresToCensor[name] = mergeCensorBox(defaultBox, root["feature_overrides"][name], "feature_overrides." + name);
        else
            featuresToCensor[name] = defaultBox;
    }

    std::variant<CsBlur, CsPixel, CsBar> inverseCensorStyle = CsBlur{31};
    if (root.contains("inverse_censor_style")) {
        CensorStyle parsed = parseCensorStyle(root["inverse_censor_style"], "inverse_censor_style");
        if      (std::holds_alternative<CsBlur> (parsed)) inverseCensorStyle = std::get<CsBlur> (parsed);
        else if (std::holds_alternative<CsPixel>(parsed)) inverseCensorStyle = std::get<CsPixel>(parsed);
        else if (std::holds_alternative<CsBar>  (parsed)) inverseCensorStyle = std::get<CsBar>  (parsed);
        else logWarning("inverse_censor_style must be blur, pixel, or bar. Defaulting to blur.");
    } else {
        logWarning("Missing key 'inverse_censor_style', defaulting to blur(31).");
    }

    bool body_seg_override = false;
    bool has_body_seg_override = false;
    if (root.find("body_seg_override") != root.end()) {
        has_body_seg_override = true;
        body_seg_override = root.value("body_seg_override", false);
    }

    // Computed before the map is moved into the result below.
    const bool requiresBodySeg = anyRequireBodySeg(featuresToCensor);

    return CensorConfig{
        .features_to_censor             = std::move(featuresToCensor),
        .merge_overlapping_censor_boxes = root.value("merge_overlapping_censor_boxes", false),
        .merge_overlapping_borders      = root.value("merge_overlapping_borders",      false),
        .enable_overlays                = root.value("enable_overlays",                true),
        .force_inverse_censor           = root.value("force_inverse_censor",           false),
        .inverse_censor_style           = inverseCensorStyle,
        .enable_watermark               = root.value("enable_watermark",               false),
        .stickers_dir                   = root.value("stickers_dir",                   std::string("./data/stickers")),
        .body_conf_threshold            = root.value("body_conf_threshold",           0.5f),
        .requires_body_seg              = requiresBodySeg,
        .has_body_seg_override          = has_body_seg_override,
        .body_seg_override              = body_seg_override
    };
}

json readConfigFile(const std::string& path) {
    const std::filesystem::path p(path);
    const auto ext = p.extension().string();

    if (ext == ".json") {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error("Failed to open JSON file: " + path);
        return json::parse(f);
    }

    // Treat everything else as YAML
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Failed to load YAML file '" + path + "': " + e.what());
    }
    return yamlToJson(root);
}

CensorConfig loadCensorConfig(const std::string& path) {
    return censorConfigFromJson(readConfigFile(path));
}

int getCensorStylePriority(const CensorStyle style) {
    if (std::holds_alternative<CsAIRemove>(style)) return 0;
    if (std::holds_alternative<CsBlur>   (style)) return 5;
    if (std::holds_alternative<CsPixel>  (style)) return 10;
    if (std::holds_alternative<CsBar>    (style)) return 20;
    return 100;
}
