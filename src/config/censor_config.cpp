#include "censor_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "config_utils.h"
#include "../draw/custom_style.h"
#include <filesystem>
#include <regex>

using json = nlohmann::json;

static void logWarning(const std::string& msg) { logConfigWarning(msg); }

// Defaults for settings a censor config leaves out (the same as the python backend's).
static constexpr int   DEFAULT_BLUR_STRENGTH = 31;   // also the fallback style for a missing or unknown type, and the inverse censor style
static constexpr int   DEFAULT_PIXEL_FACTOR  = 20;
static constexpr float DEFAULT_AREA_SAFETY   = 0.1f; // width_area_safety and height_area_safety

// -------------------------------------- Known keys --------------------------------------
// A misspelled key (e.g. `min_prob` for `min_probability`) used to be ignored
// silently, leaving the default in effect. Warn and suggest the likely key.

static const std::vector<std::string> ROOT_KEYS = {
    "features_to_censor", "default_censor_config", "feature_overrides",
    "merge_overlapping_borders", "enable_overlays",
    "force_inverse_censor", "inverse_censor_style", "enable_watermark", "stickers_dir",
    "custom_styles_dir",  // the folder of custom style sources (censor_core loads plugin_path; this is only used to
                          // tell an installed style in merge_overlapping_areas)
    "merge_overlapping_areas",
};
static const std::vector<std::string> BUILTIN_CENSOR_STYLES = {"ai_remove", "bar", "blur", "debug", "pixel"};
static const std::string DEFAULT_CUSTOM_STYLES_DIR = "./data/custom_censor_style";
static const std::map<std::string, std::string> REMOVED_ROOT_KEYS = {
    {"body_conf_threshold", "set min_probability on the segmentation label (e.g. feature_overrides.BODY)."},
    {"body_seg_override",   "models now run when the censor config needs their labels."},
    {"merge_overlapping_censor_boxes", "it merged duplicate detections from multi-pass detection, which censor_core never had."},
};
static const std::vector<std::string> CENSOR_BOX_KEYS = {
    "censor_style", "overlay", "shape", "border", "width_area_safety", "height_area_safety",
    "time_safety", "min_probability", "inverse", "clip_to",
};
static const std::map<std::string, std::string> REMOVED_BOX_KEYS = {
    {"intersect_human", "use clip_to: [<segmentation label>], e.g. clip_to: [BODY]."},
};

// -------------------------------------- Forward declarations --------------------------------------

static cv::Scalar             parseColor(const json& j);
static Shape                  parseShape(const std::string &s);
static CensorStyle            parseCensorStyle(const json& j, const std::string& where, bool inverse = false);
static std::optional<Overlay> parseOverlay(const json& j, const std::string& where);
static std::optional<Border>  parseBorder(const json& j, const std::string& where);
static CensorBox              parseCensorBox(const json& j, const std::string& where);
static CensorBox              mergeCensorBox(const CensorBox& base, const json& overrides, const std::string& where);

// -------------------------------------- Helpers --------------------------------------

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
    if (shape == "MASK")      return MASK;
    if (shape != "DEFAULT")
        logWarning("Unknown shape '" + shape + "', defaulting to DEFAULT"
                   + didYouMean(shape, {"DEFAULT", "ELLIPSE", "CIRCLE", "RECTANGLE", "MASK"}) + ".");
    return DEFAULT;
}

static const std::regex CUSTOM_TYPE_RE(R"(^\s*custom\s*(,|$))");
static const std::regex CUSTOM_SHORTHAND_RE(R"(^\s*custom\s*,\s*(.*?)\s*$)");

/// type: custom with name: <name>, or the shorthand type: "custom, <name>". plugin_path is the compiled plugin,
/// set by the application (CensorTool builds it from the style's style.cpp).
/// {style name: bool}. Names are built-in types or "custom, <name>". A name that is not a built-in type or an
/// installed custom style (a folder in stylesDir), or a value that is not true/false, is a warning and left out.
static std::map<std::string, bool> parseMergeOverlappingAreas(const json& j, const std::filesystem::path& stylesDir) {
    const std::string where = "merge_overlapping_areas";
    std::map<std::string, bool> result;
    if (j.is_null())
        return result;
    if (!j.is_object()) {
        logWarning(where + " must be a mapping of censor style names to true/false; ignored.");
        return result;
    }
    for (const auto& [rawKey, value] : j.items()) {
        std::string key = rawKey;
        std::smatch match;
        if (std::regex_search(key, CUSTOM_TYPE_RE)) {
            const std::string name = std::regex_match(key, match, CUSTOM_SHORTHAND_RE) ? match[1].str() : "";
            std::error_code ec;
            if (name.empty() || !std::filesystem::is_directory(stylesDir / name, ec)) {
                logWarning(where + ": '" + rawKey + "' is not an installed custom style (no folder "
                           + (stylesDir / name).string() + "); ignored.");
                continue;
            }
            key = "custom, " + name;
        } else if (std::find(BUILTIN_CENSOR_STYLES.begin(), BUILTIN_CENSOR_STYLES.end(), key) == BUILTIN_CENSOR_STYLES.end()) {
            logWarning(where + ": unknown censor style '" + key + "'" + didYouMean(key, BUILTIN_CENSOR_STYLES)
                       + "; ignored. Custom styles are written 'custom, <name>'.");
            continue;
        }
        if (!value.is_boolean()) {
            logWarning(where + "." + key + " must be true or false, got " + value.dump() + "; using "
                       + (DEFAULT_MERGE_OVERLAPPING_AREAS ? "true" : "false") + ".");
            continue;
        }
        result[key] = value.get<bool>();
    }
    return result;
}

static CsCustom parseCustomStyle(const json& j, const std::string& type, const std::string& where, bool inverse) {
    std::string name;
    std::smatch match;
    const bool shorthand = std::regex_match(type, match, CUSTOM_SHORTHAND_RE);
    if (shorthand)
        name = match[1].str();
    if (j.contains("name")) {
        const auto given = j["name"].is_string() ? j["name"].get<std::string>() : j["name"].dump();
        if (shorthand && given != name)
            throw std::runtime_error(where + ": type '" + type + "' and name '" + given + "' name different custom styles.");
        name = given;
    }
    if (name.empty())
        throw std::runtime_error(where + ": a custom censor_style needs a name: type: custom with name: <folder>, "
                                 "or type: 'custom, <folder>'.");
    if (!j.contains("plugin_path") || !j["plugin_path"].is_string())
        throw std::runtime_error(where + ": custom style '" + name + "' has no plugin_path (the compiled style). "
                                 "CensorTool sets it when it builds the style's style.cpp.");

    json options = json::object();
    for (const auto& [key, value] : j.items())
        if (key != "type" && key != "name" && key != "plugin_path")
            options[key] = value;

    try {
        const auto plugin = loadCustomStylePlugin(j["plugin_path"].get<std::string>(), name);
        CsCustom style{name, plugin, std::make_shared<const CustomStyleOptions>(options), plugin->priority};
        if (inverse && plugin->inverse == nullptr)
            throw std::runtime_error("custom style '" + name + "' can't be used as inverse_censor_style: it has no "
                                     "cs_inverse function.");
        validateCustomStyle(style);
        return style;
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(where + ": " + e.what());
    }
}

static CensorStyle parseCensorStyle(const json& j, const std::string& where, bool inverse) {
    if (!j.contains("type")) {
        logWarning("Missing censor_style type, defaulting to blur(" + std::to_string(DEFAULT_BLUR_STRENGTH) + ").");
        return CsBlur{DEFAULT_BLUR_STRENGTH};
    }

    const auto type = j["type"].get<std::string>();
    const std::string here = where + " (type '" + type + "')";

    if (type == "blur") warnUnknownKeys(j, {"type", "strength"}, here);
    if (type == "pixel") warnUnknownKeys(j, {"type", "factor"}, here);
    if (type == "bar" || type == "debug") warnUnknownKeys(j, {"type", "color"}, here);
    if (type == "ai_remove") warnUnknownKeys(j, {"type", "comfy_host", "comfy_port", "comfy_workflow"}, here);

    if (type == "blur")
        return CsBlur{ j.value("strength", DEFAULT_BLUR_STRENGTH) };

    if (type == "pixel")
        return CsPixel{ j.value("factor", DEFAULT_PIXEL_FACTOR) };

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

    if (std::regex_search(type, CUSTOM_TYPE_RE))
        return parseCustomStyle(j, type, here, inverse);

    logWarning("Unknown censor_style type '" + type + "', defaulting to blur(" + std::to_string(DEFAULT_BLUR_STRENGTH) + ").");
    return CsBlur{DEFAULT_BLUR_STRENGTH};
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
        warnUnknownKeys(j, {"type", "probability", "categories", "stickers"}, where);
        OvSticker ov;
        ov.probability = j.value("probability", 1.0f);
        std::vector<std::string> entries;
        if (j.contains("stickers") && j["stickers"].is_array())
            for (const auto& s : j["stickers"])
                entries.push_back(s.get<std::string>());
        if (j.contains("categories") && !j["categories"].is_null()) {
            logWarning(where + ": overlay 'categories' is deprecated, put the folders in 'stickers' instead.");
            if (j["categories"].is_array())
                for (const auto& c : j["categories"])
                    entries.push_back(c.get<std::string>());
        }
        for (auto& e : entries)  // without duplicates, keeping the order
            if (std::find(ov.stickers.begin(), ov.stickers.end(), e) == ov.stickers.end())
                ov.stickers.push_back(std::move(e));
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

static std::vector<std::string> parseLabelList(const json& j, const std::string& key, const std::string& where) {
    std::vector<std::string> out;
    if (!j.contains(key) || j[key].is_null()) return out;
    const auto& v = j[key];
    if (v.is_string()) {
        out.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const auto& item : v) out.push_back(item.get<std::string>());
    } else {
        throw std::runtime_error(where + "." + key + " must be a label or a list of labels.");
    }
    return out;
}

static CensorBox parseCensorBox(const json& j, const std::string& where) {
    if (!j.contains("censor_style"))
        throw std::runtime_error(where + " is missing required key 'censor_style'.");
    warnUnknownKeys(j, CENSOR_BOX_KEYS, where, REMOVED_BOX_KEYS);

    return CensorBox{
        .style               = parseCensorStyle(j["censor_style"], where + ".censor_style"),
        .overlay             = j.contains("overlay") ? parseOverlay(j["overlay"], where + ".overlay") : std::nullopt,
        .shape               = parseShape(j.value("shape", "DEFAULT")),
        .border              = j.contains("border")  ? parseBorder(j["border"], where + ".border")   : std::nullopt,
        .width_area_safety   = j.value("width_area_safety",  DEFAULT_AREA_SAFETY),
        .height_area_safety  = j.value("height_area_safety", DEFAULT_AREA_SAFETY),
        .time_safety         = j.value("time_safety",        0.0f),
        .min_probability     = j.value("min_probability",    0.5f),
        .inverse             = j.value("inverse",            false),
        .clip_to             = parseLabelList(j, "clip_to", where),
    };
}

static CensorBox mergeCensorBox(const CensorBox& base, const json& overrides, const std::string& where) {
    warnUnknownKeys(overrides, CENSOR_BOX_KEYS, where, REMOVED_BOX_KEYS);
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
    if (overrides.contains("clip_to"))            out.clip_to             = parseLabelList(overrides, "clip_to", where);
    return out;
}

// -------------------------------------- Public API --------------------------------------

CensorConfig censorConfigFromJson(const json& root) {
    if (!root.contains("default_censor_config"))
        throw std::runtime_error("Missing required key: default_censor_config");
    if (!root.contains("features_to_censor"))
        throw std::runtime_error("Missing required key: features_to_censor");

    warnUnknownKeys(root, ROOT_KEYS, "the censor config", REMOVED_ROOT_KEYS);
    const CensorBox defaultBox = parseCensorBox(root["default_censor_config"], "default_censor_config");

    std::map<std::string, CensorBox> featuresToCensor;
    for (const auto& feature : root["features_to_censor"]) {
        const auto name = feature.get<std::string>();
        if (root.contains("feature_overrides") && root["feature_overrides"].contains(name))
            featuresToCensor[name] = mergeCensorBox(defaultBox, root["feature_overrides"][name], "feature_overrides." + name);
        else
            featuresToCensor[name] = defaultBox;
    }

    InverseCensorStyle inverseCensorStyle = CsBlur{DEFAULT_BLUR_STRENGTH};
    if (root.contains("inverse_censor_style")) {
        CensorStyle parsed = parseCensorStyle(root["inverse_censor_style"], "inverse_censor_style", true);
        if      (std::holds_alternative<CsBlur>  (parsed)) inverseCensorStyle = std::get<CsBlur>  (parsed);
        else if (std::holds_alternative<CsPixel> (parsed)) inverseCensorStyle = std::get<CsPixel> (parsed);
        else if (std::holds_alternative<CsBar>   (parsed)) inverseCensorStyle = std::get<CsBar>   (parsed);
        else if (std::holds_alternative<CsCustom>(parsed)) inverseCensorStyle = std::get<CsCustom>(parsed);
        else logWarning("inverse_censor_style must be blur, pixel, bar or custom. Defaulting to blur(" + std::to_string(DEFAULT_BLUR_STRENGTH) + ").");
    } else {
        logWarning("Missing key 'inverse_censor_style', defaulting to blur(" + std::to_string(DEFAULT_BLUR_STRENGTH) + ").");
    }

    // Score threshold for each clip_to target: its own min_probability when it is
    // censored or overridden, otherwise the default.
    std::map<std::string, float> clipMinProbability;
    for (const auto& [_, box] : featuresToCensor) {
        for (const auto& target : box.clip_to) {
            float minProb = defaultBox.min_probability;
            if (const auto it = featuresToCensor.find(target); it != featuresToCensor.end())
                minProb = it->second.min_probability;
            else if (root.contains("feature_overrides") && root["feature_overrides"].contains(target)
                     && root["feature_overrides"][target].contains("min_probability"))
                minProb = root["feature_overrides"][target]["min_probability"].get<float>();
            clipMinProbability[target] = minProb;
        }
    }

    return CensorConfig{
        .features_to_censor             = std::move(featuresToCensor),
        .merge_overlapping_borders      = root.value("merge_overlapping_borders",      false),
        .enable_overlays                = root.value("enable_overlays",                true),
        .force_inverse_censor           = root.value("force_inverse_censor",           false),
        .inverse_censor_style           = inverseCensorStyle,
        .enable_watermark               = root.value("enable_watermark",               false),
        .stickers_dir                   = root.value("stickers_dir",                   std::string("./data/stickers")),
        .clip_min_probability           = std::move(clipMinProbability),
        .merge_overlapping_areas        = parseMergeOverlappingAreas(
            root.contains("merge_overlapping_areas") ? root["merge_overlapping_areas"] : json(),
            root.contains("custom_styles_dir") && root["custom_styles_dir"].is_string()
                ? root["custom_styles_dir"].get<std::string>() : DEFAULT_CUSTOM_STYLES_DIR),
    };
}

CensorConfig loadCensorConfig(const std::string& path) {
    return censorConfigFromJson(readConfigFile(path));
}

bool operator==(const CsBlur& a, const CsBlur& b)   { return a.strength == b.strength; }
bool operator==(const CsPixel& a, const CsPixel& b) { return a.factor == b.factor; }
bool operator==(const CsBar& a, const CsBar& b)     { return a.color == b.color; }
bool operator==(const CsDebug& a, const CsDebug& b) { return a.color == b.color; }
bool operator==(const CsAIRemove& a, const CsAIRemove& b) {
    return a.comfy_host == b.comfy_host && a.comfy_port == b.comfy_port && a.comfy_workflow == b.comfy_workflow;
}
bool operator==(const CsCustom& a, const CsCustom& b) {
    return a.name == b.name && a.plugin == b.plugin && a.options->json == b.options->json;
}

std::string censorStyleName(const CensorStyle& style) {
    return std::visit([](const auto& s) -> std::string {
        using T = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<T, CsBlur>)     return "blur";
        if constexpr (std::is_same_v<T, CsPixel>)    return "pixel";
        if constexpr (std::is_same_v<T, CsBar>)      return "bar";
        if constexpr (std::is_same_v<T, CsAIRemove>) return "ai_remove";
        if constexpr (std::is_same_v<T, CsDebug>)    return "debug";
        if constexpr (std::is_same_v<T, CsCustom>)   return "custom, " + s.name;
    }, style);
}

bool CensorConfig::mergesOverlapping(const CensorStyle& style) const {
    const auto it = merge_overlapping_areas.find(censorStyleName(style));
    return it != merge_overlapping_areas.end() ? it->second : DEFAULT_MERGE_OVERLAPPING_AREAS;
}

int getCensorStylePriority(const CensorStyle style) {
    if (std::holds_alternative<CsAIRemove>(style)) return 0;
    if (std::holds_alternative<CsBlur>   (style)) return 5;
    if (std::holds_alternative<CsPixel>  (style)) return 10;
    if (std::holds_alternative<CsBar>    (style)) return 20;
    if (std::holds_alternative<CsCustom> (style)) return std::get<CsCustom>(style).priority;
    return 100;
}
