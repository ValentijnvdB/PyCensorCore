#ifndef CENSORCORE_GENERAL_CONFIG_H
#define CENSORCORE_GENERAL_CONFIG_H
#include <atomic>
#include <stdexcept>
#include <string>

struct CoreConfig {
    bool        nudenet_gpu_enabled     = false;
    int         nn_cuda_device_id       = 0;

    bool        hd_gpu_enabled          = false;
    int         hd_cuda_device_id       = 0;

    bool        ed_gpu_enabled          = false;
    int         ed_cuda_device_id       = 0;

    bool        debug                   = false;

    std::string nudenet_path            = "./models/640m.onnx";
    std::string hd_model                = "./models/yolo/yolo26n-seg.onnx";
    float nudenet_min_confidence        = 0.0;
    float hd_min_confidence             = 0.0;
};

class AppConfig {
public:
    static AppConfig& instance() {
        static AppConfig inst;
        return inst;
    }

    // Called once from Python at startup
    void initialize(const CoreConfig &flags) {
        if (initialized_.exchange(true))
            throw std::runtime_error("AppConfig already initialized");
        flags_ = flags;
    }

    [[nodiscard]] const CoreConfig& flags() const {
        if (!initialized_)
            throw std::runtime_error("AppConfig not yet initialized");
        return flags_;
    }

private:
    AppConfig() = default;
    CoreConfig flags_;
    std::atomic<bool> initialized_ = false;
};

#endif
