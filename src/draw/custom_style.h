#ifndef CENSORCORE_CUSTOM_STYLE_H
#define CENSORCORE_CUSTOM_STYLE_H

#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "censor_style_plugin.h"

struct Box;
struct CsCustom;

/// A loaded custom style plugin (a shared library with the functions of censor_style_plugin.h).
struct CustomStylePlugin {
    using CensorFn   = int (*)(cs_image*, const cs_mask*, const cs_options*, const cs_context*, char*, int);
    using ValidateFn = int (*)(const cs_options*, char*, int);
    using InverseFn  = int (*)(cs_image*, const cs_options*, char*, int);
    using PriorityFn = int (*)();

    std::string path;
    CensorFn    censor   = nullptr;
    ValidateFn  validate = nullptr;   // optional
    InverseFn   inverse  = nullptr;   // optional
    int         priority = 15;
};

/// The options of a custom style, in the form the plugin gets them.
struct CustomStyleOptions {
    std::string              json;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::vector<const char*> key_ptrs;
    std::vector<const char*> value_ptrs;

    explicit CustomStyleOptions(const nlohmann::json& options);
    cs_options view() const;
};

constexpr int DEFAULT_CUSTOM_STYLE_PRIORITY = 15;

/// Loads the plugin at path (once per path; never unloaded). Throws std::runtime_error when it can't be used.
std::shared_ptr<const CustomStylePlugin> loadCustomStylePlugin(const std::string& path, const std::string& name);

/// Calls the plugin's cs_validate, if it has one. Throws std::runtime_error when it rejects the options.
void validateCustomStyle(const CsCustom& style);

/// Censors the box's area with the plugin (in place). Throws std::runtime_error when the plugin fails.
void customCensorArea(cv::Mat& image, const Box& box, const CsCustom& style);

/// Censors the whole image with the plugin's cs_inverse (in place).
void customInverseCensor(cv::Mat& image, const CsCustom& style);

#endif // CENSORCORE_CUSTOM_STYLE_H
