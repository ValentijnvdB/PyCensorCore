#ifndef CENSORCORE_CENSORCONFIG_H
#define CENSORCORE_CENSORCONFIG_H

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "config_utils.h"
#include <opencv2/core.hpp>

enum Shape {
    DEFAULT,    // the detection's own shape: its outline if it has one, otherwise its box
    ELLIPSE,
    CIRCLE,
    RECTANGLE,
    MASK,       // the detection's segmentation outline (segmentation models only)
};

// -------------------------------- Censor styles --------------------------------
struct CsBlur     { int strength; };
struct CsPixel    { int factor; };
struct CsBar      { cv::Scalar color; };
struct CsDebug    { cv::Scalar color; };
struct CsAIRemove {
    std::string comfy_host;
    int         comfy_port;
    std::string comfy_workflow;
};

struct CustomStylePlugin;
struct CustomStyleOptions;
/// A custom style: a plugin (shared library) built from the user's style.cpp, see censor_style_plugin.h.
struct CsCustom {
    std::string                                name;
    std::shared_ptr<const CustomStylePlugin>   plugin;
    std::shared_ptr<const CustomStyleOptions>  options;   // the censor_style keys other than type, name, plugin_path
    int                                        priority;
};

bool operator==(const CsBlur& a, const CsBlur& b);
bool operator==(const CsPixel& a, const CsPixel& b);
bool operator==(const CsBar& a, const CsBar& b);
bool operator==(const CsDebug& a, const CsDebug& b);
bool operator==(const CsAIRemove& a, const CsAIRemove& b);
bool operator==(const CsCustom& a, const CsCustom& b);   // same plugin and options

using CensorStyle = std::variant<CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug, CsCustom>;
using InverseCensorStyle = std::variant<CsBlur, CsPixel, CsBar, CsCustom>;

// -------------------------------- Overlays --------------------------------
struct OvText {
    std::vector<std::string> values;
    float      probability;
    cv::Scalar color;
    int        thickness;
    float      font_scale;
    int        font;
};
struct OvSticker {
    float                    probability;
    // Folders (all images in them, subfolders included) and/or single images, relative to stickers_dir.
    // Empty: all stickers.
    std::vector<std::string> stickers;
};

using Overlay = std::variant<OvText, OvSticker>;

// -------------------------------- Border --------------------------------
struct Border {
    cv::Scalar color;
    int        thickness;
};

// -------------------------------- CensorBox --------------------------------
struct CensorBox {
    CensorStyle              style;
    std::optional<Overlay>   overlay;
    Shape                    shape;
    std::optional<Border>    border;
    float                    width_area_safety;
    float                    height_area_safety;
    float                    time_safety;
    float                    min_probability;
    bool                     inverse;
    std::vector<std::string> clip_to;   // clip the shape to these (segmentation) labels
};

// -------------------------------- CensorConfig --------------------------------
struct CensorConfig {
    std::map<std::string, CensorBox>         features_to_censor;
    bool                                     merge_overlapping_borders;
    bool                                     enable_overlays;
    bool                                     force_inverse_censor;
    InverseCensorStyle                       inverse_censor_style;
    bool                                     enable_watermark;
    std::filesystem::path                    stickers_dir;          // root folder for sticker overlays
    std::map<std::string, float>             clip_min_probability;  // clip_to target -> score threshold
    // style name (see censorStyleName) -> whether overlapping areas of that style are censored as one;
    // styles not in it are (DEFAULT_MERGE_OVERLAPPING_AREAS)
    std::map<std::string, bool>              merge_overlapping_areas;

    bool mergesOverlapping(const CensorStyle& style) const;
};

constexpr bool DEFAULT_MERGE_OVERLAPPING_AREAS = true;

// -------------------------------- Public API --------------------------------

/// Load from a .yml, .yaml, or .json file path.
CensorConfig  loadCensorConfig(const std::string& path);

/// Construct directly from a parsed JSON object (used by pybind11 bindings).
CensorConfig  censorConfigFromJson(const nlohmann::json& j);

/// The name of a style as merge_overlapping_areas writes it: "blur", "custom, <name>".
std::string censorStyleName(const CensorStyle& style);

/// Return the priority of a censor style. Lower = higher priority.
int getCensorStylePriority(CensorStyle style);

#endif // CENSORCORE_CENSORCONFIG_H
