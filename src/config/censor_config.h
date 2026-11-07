#ifndef CENSORCORE_CENSORCONFIG_H
#define CENSORCORE_CENSORCONFIG_H

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

enum Shape {
    DEFAULT,
    ELLIPSE,
    CIRCLE,
    RECTANGLE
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

using CensorStyle = std::variant<CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug>;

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
    std::vector<std::string> categories;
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
    bool                     intersect_human;
};

// -------------------------------- CensorConfig --------------------------------
struct CensorConfig {
    std::map<std::string, CensorBox>         features_to_censor;
    bool                                     merge_overlapping_censor_boxes;
    bool                                     merge_overlapping_borders;
    bool                                     enable_overlays;
    bool                                     force_inverse_censor;
    std::variant<CsBlur, CsPixel, CsBar>     inverse_censor_style;
    bool                                     enable_watermark;
    std::filesystem::path                    stickers_dir;          // root folder for sticker overlays
    float                                    body_conf_threshold;
    bool                                     requires_body_seg;     // shortcut: has a feature that requires body segmentation
    bool                                     has_body_seg_override; // whether to override the body segmentation run
    bool                                     body_seg_override;     // value of override: false -> never run; true -> always run
};

// -------------------------------- Public API --------------------------------

/// Read a .yml, .yaml, or .json file into JSON without interpreting it.
nlohmann::json readConfigFile(const std::string& path);

/// Load from a .yml, .yaml, or .json file path.
CensorConfig  loadCensorConfig(const std::string& path);

/// Construct directly from a parsed JSON object (used by pybind11 bindings).
CensorConfig  censorConfigFromJson(const nlohmann::json& j);

/// Return the priority of a censor style. Lower = higher priority.
int getCensorStylePriority(CensorStyle style);

#endif // CENSORCORE_CENSORCONFIG_H
