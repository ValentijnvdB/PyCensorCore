#ifndef CENSORCORE_YOLO_MODEL_H
#define CENSORCORE_YOLO_MODEL_H

#include <map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../../detection/detection_types.h"
#include "../../inference/inference_worker.h"
#include "../../geometry/polygon.h"
#include "../../inference/onnx_session.h"

/** How an image is fitted to the model input. */
enum class ResizeMode {
    Letterbox,  // keep aspect ratio, pad to the input size (Ultralytics default)
    Stretch,    // resize to the input size, ignoring aspect ratio
    Rect,       // keep aspect ratio, pad only to a multiple of 32 (dynamic-input models only)
};

/** Output tensor layout of a YOLO export. */
enum class YoloLayout {
    Auto,       // detect from metadata and output shapes
    V8,         // YOLOv8/v11: [1, 4 + nc + nm, anchors], needs NMS
    EndToEnd,   // YOLOv10/YOLO26: [1, max_det, 6 + nm] = x1 y1 x2 y2 conf cls (coeffs), no NMS
};

enum class YoloTask { Detect, Segment };

struct YoloOptions {
    ResizeMode               resize          = ResizeMode::Letterbox;
    YoloLayout               layout          = YoloLayout::Auto;
    float                    min_confidence  = 0.25f;
    float                    nms_iou         = 0.7f;   // V8 layout only
    bool                     agnostic_nms    = false;  // NMS across classes instead of per class
    int                      max_det         = 300;    // 0 = no limit
    float                    mask_threshold  = 0.5f;
    std::vector<int>         classes;                  // keep only these class ids; empty keeps all
    std::vector<std::string> class_names;              // keep only these classes, by (model or output) name
    std::vector<std::string> names;                    // overrides the class names in the model
    std::map<std::string, std::string> label_map;      // model name -> output label
    std::string              label_prefix;             // prepended to names not in label_map
    int                      imgsz           = 0;      // input size if the model doesn't fix it; 0 = metadata or 640
};

/** Maps model-input coordinates back to the original image: orig = (model - pad) / scale. */
struct InputTransform {
    float    scaleX = 1.f, scaleY = 1.f;
    float    padX   = 0.f, padY   = 0.f;
    cv::Size original;                 // original image size
    cv::Size input;                    // model input size (W x H)
};

struct PreparedInput {
    InferenceInput input;
    InputTransform transform;
};

/**
 * Pre- and post-processing for one YOLO ONNX export.
 *
 * Reads class names, input size, task and layout from the model (Ultralytics
 * metadata + tensor shapes), with YoloOptions as overrides. Inference itself
 * is done elsewhere (InferenceWorker); this class is stateless after
 * construction and safe to use from several threads.
 */
class YoloModel {
public:
    YoloModel(const OnnxSession& session, YoloOptions options);

    /** Resizes and normalizes the image. requestedSize is used only for dynamic-input models. */
    [[nodiscard]] PreparedInput prepare(const cv::Mat& image, int requestedSize) const;

    /** Decodes raw outputs into detections in original-image coordinates. */
    [[nodiscard]] std::vector<Detection> decode(const DetectorOutput& output, const InputTransform& transform) const;

    [[nodiscard]] const std::vector<std::string>& names() const { return _names; }
    [[nodiscard]] YoloTask   task()   const { return _numMasks > 0 ? YoloTask::Segment : YoloTask::Detect; }
    [[nodiscard]] YoloLayout layout() const { return _layout; }
    [[nodiscard]] bool       dynamicInput() const { return _dynamic; }
    [[nodiscard]] cv::Size   inputSize() const { return _inputSize; }  // fixed or default size
    [[nodiscard]] const YoloOptions& options() const { return _options; }

    /** Output label for a class id; falls back to "class_<id>" when the model has no names. */
    [[nodiscard]] std::string label(int classId) const;

    /** Every label this model can output (after the class filter and renaming); empty if unknown. */
    [[nodiscard]] std::vector<std::string> outputLabels() const;

    /** Number of classes, from the names or the output shape; 0 if unknown. */
    [[nodiscard]] int numClasses() const { return _numClasses; }

private:
    struct Candidate {
        int        classId;
        float      score;
        float      x1, y1, x2, y2;  // corners in model-input coordinates
        int        index;  // anchor (V8) or row (EndToEnd), to look up mask coefficients
    };

    std::vector<Candidate> decodeV8(const DetectorOutput& output) const;
    std::vector<Candidate> decodeEndToEnd(const DetectorOutput& output, const InputTransform& t) const;
    [[nodiscard]] bool     classAllowed(int classId) const;
    std::vector<Polygon>   maskPolygons(const Candidate& c, const DetectorOutput& output, const InputTransform& t) const;

    YoloOptions              _options;
    std::string              _modelName;
    std::vector<std::string> _names;       // output labels, indexed by class id
    int                      _numClasses = 0;
    YoloLayout               _layout   = YoloLayout::V8;
    int                      _numMasks = 0;
    bool                     _dynamic  = false;
    cv::Size                 _inputSize{640, 640};
};

// -------------------------------- parsing helpers (exposed for tests) --------------------------------

/** Parses Ultralytics' names metadata, e.g. "{0: 'person', 1: 'bicycle'}". */
std::vector<std::string> parseYoloNames(const std::string& text);

/** Parses Ultralytics' imgsz metadata, e.g. "[640, 640]" (H, W) or "640". */
cv::Size parseYoloImgsz(const std::string& text);

ResizeMode resizeModeFromString(const std::string& s);
YoloLayout layoutFromString(const std::string& s);
std::string toString(ResizeMode m);
std::string toString(YoloLayout l);
std::string toString(YoloTask t);

#endif // CENSORCORE_YOLO_MODEL_H
