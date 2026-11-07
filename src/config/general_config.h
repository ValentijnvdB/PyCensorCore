#ifndef CENSORCORE_GENERAL_CONFIG_H
#define CENSORCORE_GENERAL_CONFIG_H

#include <string>

/**
 * Model and device settings for one ImagePipeline.
 *
 * Passed to the pipeline's constructor; each pipeline owns its own model
 * sessions, so several pipelines with different settings can coexist.
 */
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
    std::string ed_model                = "./models/pfld.onnx";
    // Model-level score floors. Detections below these are dropped before
    // caching and filtering, so keep them at or below every min_probability.
    float       nudenet_min_confidence  = 0.05f;
    float       hd_min_confidence       = 0.05f;
};

#endif
