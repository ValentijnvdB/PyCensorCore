#include "custom_style.h"

#include <map>
#include <mutex>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "../box/box.h"
#include "../config/censor_config.h"

#if defined(_WIN32)
#else
#include <dlfcn.h>
#endif

namespace {

constexpr int ERROR_SIZE = 1024;

std::mutex g_plugins_mutex;
std::map<std::string, std::shared_ptr<const CustomStylePlugin>> g_plugins;

std::string errorText(const char* buffer) {
    return buffer[0] != '\0' ? std::string(buffer) : std::string("(no message)");
}

cs_image asCsImage(cv::Mat& mat) {
    return cs_image{mat.data, mat.cols, mat.rows, static_cast<int>(mat.step[0]), mat.channels()};
}

void requireBgr(const cv::Mat& image, const std::string& name) {
    if (image.type() != CV_8UC3)
        throw std::runtime_error("custom style '" + name + "': expected an 8-bit BGR image.");
}

} // namespace


CustomStyleOptions::CustomStyleOptions(const nlohmann::json& options) : json(options.dump()) {
    for (const auto& [key, value] : options.items()) {
        keys.push_back(key);
        values.push_back(value.is_string() ? value.get<std::string>() : value.dump());
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        key_ptrs.push_back(keys[i].c_str());
        value_ptrs.push_back(values[i].c_str());
    }
}

cs_options CustomStyleOptions::view() const {
    return cs_options{static_cast<int>(keys.size()), key_ptrs.data(), value_ptrs.data(), json.c_str()};
}


std::shared_ptr<const CustomStylePlugin> loadCustomStylePlugin(const std::string& path, const std::string& name) {
    std::lock_guard lock(g_plugins_mutex);
    if (const auto it = g_plugins.find(path); it != g_plugins.end())
        return it->second;

#if defined(_WIN32)
    throw std::runtime_error("custom style '" + name + "': compiled custom styles are not supported on Windows.");
#else
    // Never closed: boxes and jobs may still point at its functions, and reloading a changed style gets a new path.
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* err = dlerror();
        throw std::runtime_error("custom style '" + name + "': can't load " + path + ": " + (err ? err : "unknown error"));
    }

    auto symbol = [&](const char* sym) { return dlsym(handle, sym); };

    const auto abi = reinterpret_cast<int (*)()>(symbol("cs_abi_version"));
    if (abi == nullptr || abi() != CS_PLUGIN_ABI_VERSION) {
        dlclose(handle);
        throw std::runtime_error("custom style '" + name + "': " + path + " was built for "
                                 + (abi ? "plugin ABI " + std::to_string(abi()) : std::string("no known plugin ABI"))
                                 + ", this censor_core needs ABI " + std::to_string(CS_PLUGIN_ABI_VERSION)
                                 + " (include censor_style_plugin.h and rebuild it).");
    }

    auto plugin = std::make_shared<CustomStylePlugin>();
    plugin->path     = path;
    plugin->censor   = reinterpret_cast<CustomStylePlugin::CensorFn>(symbol("cs_censor"));
    plugin->validate = reinterpret_cast<CustomStylePlugin::ValidateFn>(symbol("cs_validate"));
    plugin->inverse  = reinterpret_cast<CustomStylePlugin::InverseFn>(symbol("cs_inverse"));
    if (plugin->censor == nullptr) {
        dlclose(handle);
        throw std::runtime_error("custom style '" + name + "': " + path + " has no cs_censor function "
                                 "(is it declared extern \"C\"?).");
    }
    if (const auto priority = reinterpret_cast<CustomStylePlugin::PriorityFn>(symbol("cs_priority")))
        plugin->priority = priority();
    else
        plugin->priority = DEFAULT_CUSTOM_STYLE_PRIORITY;

    g_plugins[path] = plugin;
    return plugin;
#endif
}


void validateCustomStyle(const CsCustom& style) {
    if (style.plugin->validate == nullptr)
        return;
    char error[ERROR_SIZE] = {0};
    const cs_options options = style.options->view();
    if (style.plugin->validate(&options, error, ERROR_SIZE) != 0)
        throw std::runtime_error("custom style '" + style.name + "': invalid options: " + errorText(error));
}


void customCensorArea(cv::Mat& image, const Box& box, const CsCustom& style) {
    if (box.polygon.size() < 3 || image.empty())
        return;
    requireBgr(image, style.name);

    const cv::Rect rect = cv::boundingRect(box.polygon) & cv::Rect(0, 0, image.cols, image.rows);
    if (rect.empty())
        return;

    cv::Mat region = image(rect).clone();
    cv::Mat mask = cv::Mat::zeros(rect.size(), CV_8UC1);
    const cv::Point* pts = box.polygon.data();
    const int npts = static_cast<int>(box.polygon.size());
    cv::fillPoly(mask, &pts, &npts, 1, cv::Scalar(255), cv::LINE_8, 0, -rect.tl());

    std::vector<int> polygon;
    polygon.reserve(box.polygon.size() * 2);
    for (const auto& p : box.polygon) {
        polygon.push_back(p.x);
        polygon.push_back(p.y);
    }

    cs_image whole = asCsImage(image);
    cs_image csRegion = asCsImage(region);
    const cs_mask csMask{mask.data, mask.cols, mask.rows, static_cast<int>(mask.step[0])};
    const cs_context context{&whole, rect.x, rect.y, rect.width, rect.height, polygon.data(), npts,
                             box.label.c_str(), box.score};
    const cs_options options = style.options->view();

    char error[ERROR_SIZE] = {0};
    if (style.plugin->censor(&csRegion, &csMask, &options, &context, error, ERROR_SIZE) != 0)
        throw std::runtime_error("custom style '" + style.name + "' failed: " + errorText(error));

    cv::Mat roi = image(rect);
    region.copyTo(roi, mask);
}


void customInverseCensor(cv::Mat& image, const CsCustom& style) {
    if (image.empty())
        return;
    requireBgr(image, style.name);
    if (style.plugin->inverse == nullptr)
        throw std::runtime_error("custom style '" + style.name + "' has no cs_inverse function.");

    cv::Mat copy = image.clone();
    cs_image csImage = asCsImage(copy);
    const cs_options options = style.options->view();
    char error[ERROR_SIZE] = {0};
    if (style.plugin->inverse(&csImage, &options, error, ERROR_SIZE) != 0)
        throw std::runtime_error("custom style '" + style.name + "' inverse failed: " + errorText(error));
    copy.copyTo(image);
}
