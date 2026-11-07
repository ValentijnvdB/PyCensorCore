#ifndef CENSORCORE_ONNX_SESSION_H
#define CENSORCORE_ONNX_SESSION_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../detection/detection_types.h"

/** Where a model runs. */
struct Device {
    bool gpu            = false;
    int  cuda_device_id = 0;
    int  threads        = 1;   // ONNX Runtime intra-op CPU threads (>= 1)
};

/**
 * Intra-op threads for one of `cpuSessions` CPU models that share the machine:
 * the logical cores split evenly, at least 1. Giving every session all cores
 * oversubscribes the CPU and is slower than splitting them.
 */
int autoThreads(int cpuSessions);

/**
 * Owns one ONNX Runtime session.
 *
 * The session is created in the constructor (fail fast on a bad path) and
 * released in the destructor, so several sessions for different models can
 * coexist in one process. ORT's Session::Run is thread-safe.
 *
 * ORT types are hidden behind a pimpl so this header can be included from
 * targets that do not have the ORT include directory.
 */
class OnnxSession {
public:
    OnnxSession(const std::string& modelPath, const Device& device, std::string name);
    ~OnnxSession();

    OnnxSession(const OnnxSession&)            = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;

    /** Runs the model on one float32 input tensor and returns all outputs as float32. */
    DetectorOutput run(std::vector<float>& input, const std::vector<int64_t>& shape) const;

    /** Model name used in log and error messages. */
    [[nodiscard]] const std::string& name() const { return _name; }

    /** Shape of the first input; dynamic dimensions are -1. */
    [[nodiscard]] const std::vector<int64_t>& inputShape() const { return _inputShape; }

    /** Shapes of all outputs; dynamic dimensions are -1. */
    [[nodiscard]] const std::vector<std::vector<int64_t>>& outputShapes() const { return _outputShapes; }

    /** Custom metadata stored in the model (e.g. Ultralytics' names, imgsz, task). */
    [[nodiscard]] const std::map<std::string, std::string>& metadata() const { return _metadata; }

private:
    struct Impl;
    std::unique_ptr<Impl>               _impl;
    std::string                         _name;
    std::vector<int64_t>                _inputShape;
    std::vector<std::vector<int64_t>>   _outputShapes;
    std::map<std::string, std::string>  _metadata;
};

#endif // CENSORCORE_ONNX_SESSION_H
