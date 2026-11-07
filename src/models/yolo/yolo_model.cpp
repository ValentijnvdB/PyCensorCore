#include "yolo_model.h"

#include "../../config/config_utils.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <regex>
#include <stdexcept>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double kMinPartArea     = 100.0;  // px^2
constexpr double kMinPartFraction = 0.005;  // of the largest part

float sigmoid(const float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

/** Converts a resized BGR/gray image to an RGB float32 CHW tensor in [0, 1]. */
std::vector<float> toCHW(const cv::Mat& sized) {
    cv::Mat rgb;
    if (sized.channels() == 1)
        cv::cvtColor(sized, rgb, cv::COLOR_GRAY2RGB);
    else
        cv::cvtColor(sized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    const int h = rgb.rows, w = rgb.cols;
    std::vector<float> data(3 * static_cast<size_t>(h) * w);
    std::vector<cv::Mat> planes(3);
    for (int c = 0; c < 3; ++c)
        planes[c] = cv::Mat(h, w, CV_32F, data.data() + static_cast<size_t>(c) * h * w);
    cv::split(rgb, planes);
    return data;
}

} // namespace

// ============================================================================
//  Parsing helpers
// ============================================================================

std::vector<std::string> parseYoloNames(const std::string& text) {
    std::vector<std::pair<int, std::string>> pairs;

    // Dict form: {0: 'person', 1: "it's"}
    static const std::regex dictEntry(R"re((\d+)\s*:\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"))re");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), dictEntry); it != std::sregex_iterator(); ++it) {
        const auto& m = *it;
        pairs.emplace_back(std::stoi(m[1].str()), m[2].matched ? m[2].str() : m[3].str());
    }

    // List form: ['person', 'bicycle']
    if (pairs.empty()) {
        static const std::regex listEntry(R"re('((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")re");
        int i = 0;
        for (auto it = std::sregex_iterator(text.begin(), text.end(), listEntry); it != std::sregex_iterator(); ++it)
            pairs.emplace_back(i++, (*it)[1].matched ? (*it)[1].str() : (*it)[2].str());
    }

    int maxId = -1;
    for (const auto& [id, _] : pairs) maxId = std::max(maxId, id);
    std::vector<std::string> names(maxId + 1);
    for (int i = 0; i <= maxId; ++i) names[i] = "class_" + std::to_string(i);
    for (const auto& [id, name] : pairs) names[id] = name;
    return names;
}

cv::Size parseYoloImgsz(const std::string& text) {
    std::vector<int> values;
    static const std::regex number(R"(\d+)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), number); it != std::sregex_iterator(); ++it)
        values.push_back(std::stoi(it->str()));
    if (values.size() == 1) return {values[0], values[0]};
    if (values.size() >= 2) return {values[1], values[0]};  // metadata is [H, W]
    return {};
}

ResizeMode resizeModeFromString(const std::string& s) {
    const auto v = lower(s);
    if (v == "letterbox") return ResizeMode::Letterbox;
    if (v == "stretch")   return ResizeMode::Stretch;
    if (v == "rect")      return ResizeMode::Rect;
    throw std::invalid_argument("unknown resize mode '" + s + "' (expected letterbox, stretch or rect)");
}

YoloLayout layoutFromString(const std::string& s) {
    const auto v = lower(s);
    if (v == "auto")                        return YoloLayout::Auto;
    if (v == "v8" || v == "v11")            return YoloLayout::V8;
    if (v == "end2end" || v == "endtoend")  return YoloLayout::EndToEnd;
    throw std::invalid_argument("unknown layout '" + s + "' (expected auto, v8 or end2end)");
}

std::string toString(const ResizeMode m) {
    switch (m) {
        case ResizeMode::Letterbox: return "letterbox";
        case ResizeMode::Stretch:   return "stretch";
        case ResizeMode::Rect:      return "rect";
    }
    return "?";
}

std::string toString(const YoloLayout l) {
    switch (l) {
        case YoloLayout::Auto:     return "auto";
        case YoloLayout::V8:       return "v8";
        case YoloLayout::EndToEnd: return "end2end";
    }
    return "?";
}

std::string toString(const YoloTask t) {
    return t == YoloTask::Segment ? "segment" : "detect";
}

// ============================================================================
//  Construction: work out names, input size, task and layout
// ============================================================================

YoloModel::YoloModel(const OnnxSession& session, YoloOptions options)
    : _options(std::move(options)), _modelName(session.name())
{
    const auto fail = [&](const std::string& msg) {
        throw std::runtime_error("[" + _modelName + "] " + msg);
    };
    const auto& meta = session.metadata();
    const auto metaValue = [&](const std::string& key) -> std::string {
        const auto it = meta.find(key);
        return it == meta.end() ? "" : it->second;
    };

    // ------------------------------------ task ------------------------------------
    if (const auto task = metaValue("task"); !task.empty() && task != "detect" && task != "segment")
        fail("unsupported task '" + task + "'; only detect and segment models are supported");

    // ------------------------------------ input ------------------------------------
    const auto& in = session.inputShape();
    if (in.size() != 4) fail("expected a 4D image input (N, C, H, W)");
    if (in[1] > 0 && in[1] != 3) fail("expected 3 input channels, got " + std::to_string(in[1]));
    _dynamic = in[2] <= 0 || in[3] <= 0;

    if (!_dynamic)                         _inputSize = {static_cast<int>(in[3]), static_cast<int>(in[2])};
    else if (_options.imgsz > 0)           _inputSize = {_options.imgsz, _options.imgsz};
    else if (!metaValue("imgsz").empty())  _inputSize = parseYoloImgsz(metaValue("imgsz"));
    if (_inputSize.area() <= 0)            _inputSize = {640, 640};

    if (_options.resize == ResizeMode::Rect && !_dynamic)
        fail("resize 'rect' needs a model with a dynamic input size; this model expects "
             + std::to_string(_inputSize.width) + "x" + std::to_string(_inputSize.height));

    // ------------------------------------ names ------------------------------------
    if (!_options.names.empty())          _names = _options.names;
    else if (!metaValue("names").empty()) _names = parseYoloNames(metaValue("names"));

    // ------------------------------------ outputs ------------------------------------
    const auto& outs = session.outputShapes();
    if (outs.empty() || outs[0].size() != 3) fail("expected a 3D first output");
    if (outs.size() >= 2 && outs[1].size() == 4) {
        _numMasks = static_cast<int>(outs[1][1]);
        if (_numMasks <= 0) fail("segmentation prototype output has a dynamic channel count");
    }

    const int64_t d1 = outs[0][1], d2 = outs[0][2];
    const auto nc = static_cast<int64_t>(_names.size());
    const int64_t nm = _numMasks;

    // ------------------------------------ layout ------------------------------------
    _layout = _options.layout;
    if (_layout == YoloLayout::Auto) {
        const auto e2e = lower(metaValue("end2end"));
        if (e2e == "true")
            _layout = YoloLayout::EndToEnd;
        else if (d2 == 6 + nm && !(nc > 0 && d1 == 4 + nc + nm))
            _layout = YoloLayout::EndToEnd;
        else
            _layout = YoloLayout::V8;
    }

    if (_layout == YoloLayout::V8) {
        if (d1 > 0 && d1 <= 4 + nm)
            fail("output shape [1, " + std::to_string(d1) + ", N] has no class scores");
        if (nc > 0 && d1 > 0 && d1 != 4 + nc + nm)
            fail("model has " + std::to_string(d1 - 4 - nm) + " classes but " + std::to_string(nc) + " names");
    } else if (d2 > 0 && d2 != 6 + nm) {
        fail("end2end output should have " + std::to_string(6 + nm) + " values per row, got " + std::to_string(d2));
    }

    // ------------------------------------ labels ------------------------------------
    _numClasses = nc > 0 ? static_cast<int>(nc)
                : (_layout == YoloLayout::V8 && d1 > 0) ? static_cast<int>(d1 - 4 - nm) : 0;
    if (_names.empty())
        for (int i = 0; i < _numClasses; ++i) _names.push_back("class_" + std::to_string(i));

    const std::vector<std::string> modelNames = _names;
    for (const auto& [from, _] : _options.label_map)
        if (std::find(modelNames.begin(), modelNames.end(), from) == modelNames.end())
            fail("labels: the model has no class '" + from + "'" + didYouMean(from, modelNames));
    for (auto& name : _names) {
        const auto it = _options.label_map.find(name);
        name = it != _options.label_map.end() ? it->second : _options.label_prefix + name;
    }

    // Classes may be given by model name or by output label.
    const auto indexOf = [](const std::vector<std::string>& v, const std::string& x) {
        const auto it = std::find(v.begin(), v.end(), x);
        return it == v.end() ? -1 : static_cast<int>(it - v.begin());
    };
    for (const auto& wanted : _options.class_names) {
        int id = indexOf(modelNames, wanted);
        if (id < 0) id = indexOf(_names, wanted);
        if (id < 0) {
            auto all = modelNames;
            all.insert(all.end(), _names.begin(), _names.end());
            fail("classes: the model has no class '" + wanted + "'" + didYouMean(wanted, all));
        }
        _options.classes.push_back(id);
    }

    std::cout << "[" << _modelName << "] YOLO " << toString(task()) << ", " << toString(_layout) << " layout, "
              << (_names.empty() ? std::string("unnamed") : std::to_string(_names.size())) << " classes, input "
              << (_dynamic ? "dynamic" : std::to_string(_inputSize.width) + "x" + std::to_string(_inputSize.height))
              << ", resize " << toString(_options.resize) << std::endl;
}

std::string YoloModel::label(const int classId) const {
    if (classId >= 0 && classId < static_cast<int>(_names.size())) return _names[classId];
    return "class_" + std::to_string(classId);
}

std::vector<std::string> YoloModel::outputLabels() const {
    std::vector<std::string> labels;
    for (int i = 0; i < static_cast<int>(_names.size()); ++i)
        if (classAllowed(i)) labels.push_back(_names[i]);
    return labels;
}

bool YoloModel::classAllowed(const int classId) const {
    return _options.classes.empty()
        || std::find(_options.classes.begin(), _options.classes.end(), classId) != _options.classes.end();
}

// ============================================================================
//  Preprocessing
// ============================================================================

PreparedInput YoloModel::prepare(const cv::Mat& image, const int requestedSize) const {
    InputTransform t;
    t.original = image.size();

    // ------------------------------------ target size ------------------------------------
    int W = _inputSize.width, H = _inputSize.height;
    if (_dynamic) {
        const int target = requestedSize > 0 ? requestedSize : std::max(W, H);
        if (_options.resize == ResizeMode::Rect) {
            // Like Ultralytics' LetterBox(auto=True): fit in target x target, then
            // pad (not stretch) only up to the next multiple of 32.
            const float r    = std::min(static_cast<float>(target) / image.rows, static_cast<float>(target) / image.cols);
            const int   newW = static_cast<int>(std::round(image.cols * r));
            const int   newH = static_cast<int>(std::round(image.rows * r));
            W = newW + (target - newW) % 32;
            H = newH + (target - newH) % 32;
        } else {
            W = H = target;
        }
    }
    t.input = {W, H};

    // ------------------------------------ resize ------------------------------------
    cv::Mat sized;
    if (_options.resize == ResizeMode::Letterbox || _options.resize == ResizeMode::Rect) {
        const float r    = std::min(static_cast<float>(H) / image.rows, static_cast<float>(W) / image.cols);
        const int   newW = static_cast<int>(std::round(image.cols * r));
        const int   newH = static_cast<int>(std::round(image.rows * r));
        const int   left = static_cast<int>(std::round((W - newW) / 2.f - 0.1f));
        const int   top  = static_cast<int>(std::round((H - newH) / 2.f - 0.1f));

        cv::Mat resized;
        if (newW != image.cols || newH != image.rows)
            cv::resize(image, resized, {newW, newH}, 0, 0, cv::INTER_LINEAR);
        else
            resized = image;
        cv::copyMakeBorder(resized, sized, top, H - newH - top, left, W - newW - left,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

        t.scaleX = static_cast<float>(newW) / image.cols;
        t.scaleY = static_cast<float>(newH) / image.rows;
        t.padX   = static_cast<float>(left);
        t.padY   = static_cast<float>(top);
    } else {
        cv::resize(image, sized, {W, H});
        t.scaleX = static_cast<float>(W) / image.cols;
        t.scaleY = static_cast<float>(H) / image.rows;
    }

    return {InferenceInput{toCHW(sized), {1, 3, H, W}}, t};
}

// ============================================================================
//  Decoding
// ============================================================================

std::vector<YoloModel::Candidate> YoloModel::decodeV8(const DetectorOutput& output) const {
    const auto& shape = output.shapes[0];
    const auto& data  = output.tensors[0];
    const int C  = static_cast<int>(shape[1]);
    const int A  = static_cast<int>(shape[2]);
    const int nc = C - 4 - _numMasks;
    if (nc <= 0) throw std::runtime_error("[" + _modelName + "] output has no class scores");

    std::vector<Candidate> all;
    for (int a = 0; a < A; ++a) {
        float best = 0.f;
        int   cls  = -1;
        for (int c = 0; c < nc; ++c) {
            if (const float s = data[static_cast<size_t>(4 + c) * A + a]; s > best) {
                best = s;
                cls  = c;
            }
        }
        if (cls < 0 || best < _options.min_confidence || !classAllowed(cls)) continue;

        const float cx = data[0 * static_cast<size_t>(A) + a];
        const float cy = data[1 * static_cast<size_t>(A) + a];
        const float w  = data[2 * static_cast<size_t>(A) + a];
        const float h  = data[3 * static_cast<size_t>(A) + a];
        all.push_back({cls, best, cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h, a});
    }

    // NMS. Per-class NMS is done in one call by shifting each class to its own region.
    constexpr double kClassOffset = 7680.0;
    std::vector<cv::Rect2d> boxes;
    std::vector<float>      scores;
    boxes.reserve(all.size());
    scores.reserve(all.size());
    for (const auto& c : all) {
        const double off = _options.agnostic_nms ? 0.0 : c.classId * kClassOffset;
        boxes.emplace_back(c.x1 + off, c.y1 + off, c.x2 - c.x1, c.y2 - c.y1);
        scores.push_back(c.score);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, 0.f, _options.nms_iou, keep, 1.f, std::max(0, _options.max_det));

    std::vector<Candidate> result;
    result.reserve(keep.size());
    for (const int i : keep) result.push_back(all[i]);
    return result;
}

std::vector<YoloModel::Candidate> YoloModel::decodeEndToEnd(const DetectorOutput& output, const InputTransform& t) const {
    const auto& shape  = output.shapes[0];
    const int   rows   = static_cast<int>(shape[1]);
    const int   stride = static_cast<int>(shape[2]);
    const float* data  = output.tensors[0].data();
    const auto  W      = static_cast<float>(t.input.width);
    const auto  H      = static_cast<float>(t.input.height);

    std::vector<Candidate> result;
    for (int r = 0; r < rows && (_options.max_det <= 0 || static_cast<int>(result.size()) < _options.max_det); ++r) {
        const float* row = data + static_cast<size_t>(r) * stride;

        const float x1 = std::clamp(row[0], 0.f, W);
        const float y1 = std::clamp(row[1], 0.f, H);
        const float x2 = std::clamp(row[2], 0.f, W);
        const float y2 = std::clamp(row[3], 0.f, H);
        if (x2 <= x1 || y2 <= y1) continue;  // degenerate / unused slot

        const float conf = row[4];
        if (conf <= 0.f || conf < _options.min_confidence) continue;

        const int cls = static_cast<int>(row[5]);
        if (!classAllowed(cls)) continue;

        result.push_back({cls, conf, x1, y1, x2, y2, r});
    }
    return result;
}

std::vector<Polygon> YoloModel::maskPolygons(const Candidate& c, const DetectorOutput& output, const InputTransform& t) const {
    const auto& protoShape = output.shapes[1];
    const int   nm = static_cast<int>(protoShape[1]);
    const int   mh = static_cast<int>(protoShape[2]);
    const int   mw = static_cast<int>(protoShape[3]);
    const float* protos = output.tensors[1].data();

    // Mask coefficients of this candidate.
    std::vector<float> coeffs(nm);
    if (_layout == YoloLayout::V8) {
        const int A  = static_cast<int>(output.shapes[0][2]);
        const int nc = static_cast<int>(output.shapes[0][1]) - 4 - nm;
        for (int k = 0; k < nm; ++k)
            coeffs[k] = output.tensors[0][static_cast<size_t>(4 + nc + k) * A + c.index];
    } else {
        const float* row = output.tensors[0].data() + static_cast<size_t>(c.index) * output.shapes[0][2];
        std::copy(row + 6, row + 6 + nm, coeffs.begin());
    }

    // Mask logits (coeffs . protos) at prototype resolution, inside the box
    // plus a 1-pixel margin so bilinear upsampling has neighbours at the edges.
    const auto inW = static_cast<float>(t.input.width);
    const auto inH = static_cast<float>(t.input.height);
    const float rx = static_cast<float>(mw) / inW;
    const float ry = static_cast<float>(mh) / inH;
    const int px1 = std::clamp(static_cast<int>(std::floor(c.x1 * rx)) - 1, 0, mw);
    const int py1 = std::clamp(static_cast<int>(std::floor(c.y1 * ry)) - 1, 0, mh);
    const int px2 = std::clamp(static_cast<int>(std::ceil (c.x2 * rx)) + 1, 0, mw);
    const int py2 = std::clamp(static_cast<int>(std::ceil (c.y2 * ry)) + 1, 0, mh);
    if (px2 <= px1 || py2 <= py1) return {};

    constexpr float kOutside = -50.f;
    cv::Mat logits(mh, mw, CV_32FC1, cv::Scalar(kOutside));
    const size_t plane = static_cast<size_t>(mh) * mw;
    // Row by row, one prototype plane at a time: the inner loop walks contiguous
    // memory (and vectorises) instead of jumping a whole plane per coefficient.
    // Each pixel still sums k = 0..nm-1 in order, so the result is unchanged.
    const int roiW = px2 - px1;
    for (int y = py1; y < py2; ++y) {
        float* dst = logits.ptr<float>(y) + px1;
        std::fill(dst, dst + roiW, 0.f);
        const float* row = protos + static_cast<size_t>(y) * mw + px1;
        for (int k = 0; k < nm; ++k) {
            const float  ck  = coeffs[k];
            const float* src = row + k * plane;
            for (int x = 0; x < roiW; ++x)
                dst[x] += ck * src[x];
        }
    }

    // Box in original-image pixels.
    const int bx1 = std::clamp(static_cast<int>(std::floor((c.x1 - t.padX) / t.scaleX)), 0, t.original.width);
    const int by1 = std::clamp(static_cast<int>(std::floor((c.y1 - t.padY) / t.scaleY)), 0, t.original.height);
    const int bx2 = std::clamp(static_cast<int>(std::ceil ((c.x2 - t.padX) / t.scaleX)), 0, t.original.width);
    const int by2 = std::clamp(static_cast<int>(std::ceil ((c.y2 - t.padY) / t.scaleY)), 0, t.original.height);
    if (bx2 <= bx1 || by2 <= by1) return {};

    // Bilinear upsampling of just the box: original pixel (u, v) samples the
    // prototype at (u + 0.5) * s + offset - 0.5, where the prototype grid
    // covers the model input (letterbox padding included).
    const double sx = static_cast<double>(rx) * t.scaleX;   // proto px per original px
    const double sy = static_cast<double>(ry) * t.scaleY;
    const double ox = (bx1 + 0.5) * sx + t.padX * rx - 0.5;
    const double oy = (by1 + 0.5) * sy + t.padY * ry - 0.5;
    const cv::Mat affine = (cv::Mat_<double>(2, 3) << sx, 0, ox, 0, sy, oy);

    cv::Mat boxLogits;
    cv::warpAffine(logits, boxLogits, affine, {bx2 - bx1, by2 - by1},
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);

    // sigmoid(v) >= threshold  <=>  v >= logit(threshold)
    const float th  = std::clamp(_options.mask_threshold, 1e-4f, 1.f - 1e-4f);
    const float cut = std::log(th / (1.f - th));
    cv::Mat binary;
    cv::threshold(boxLogits, binary, cut, 255, cv::THRESH_BINARY);
    binary.convertTo(binary, CV_8UC1);

    std::vector<Polygon> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, cv::Point(bx1, by1));
    if (contours.empty()) return {};

    // Keep every part except specks: a detached hand matters, a few stray pixels do not.
    double largest = 0;
    for (const auto& c : contours) largest = std::max(largest, cv::contourArea(c));
    const double minArea = std::max(kMinPartArea, kMinPartFraction * largest);

    std::vector<Polygon> parts;
    for (const auto& c : contours) {
        if (cv::contourArea(c) < minArea) continue;
        Polygon simplified;
        cv::approxPolyDP(c, simplified, 5.0, /*closed=*/true);
        if (simplified.size() >= 3) parts.push_back(chaikin(simplified, 2));
    }
    // Largest part first.
    std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) {
        return cv::contourArea(a) > cv::contourArea(b);
    });
    return parts;
}

std::vector<Detection> YoloModel::decode(const DetectorOutput& output, const InputTransform& t) const {
    if (output.tensors.empty() || output.shapes.empty() || output.shapes[0].size() != 3)
        throw std::runtime_error("[" + _modelName + "] unexpected output");
    if (_numMasks > 0 && (output.tensors.size() < 2 || output.shapes[1].size() != 4))
        throw std::runtime_error("[" + _modelName + "] missing segmentation prototype output");

    const auto candidates = _layout == YoloLayout::V8 ? decodeV8(output) : decodeEndToEnd(output, t);

    const auto W = static_cast<float>(t.original.width);
    const auto H = static_cast<float>(t.original.height);

    std::vector<Detection> result;
    result.reserve(candidates.size());
    for (const auto& c : candidates) {
        const float x1 = std::clamp((c.x1 - t.padX) / t.scaleX, 0.f, W);
        const float y1 = std::clamp((c.y1 - t.padY) / t.scaleY, 0.f, H);
        const float x2 = std::clamp((c.x2 - t.padX) / t.scaleX, 0.f, W);
        const float y2 = std::clamp((c.y2 - t.padY) / t.scaleY, 0.f, H);
        if (x2 <= x1 || y2 <= y1) continue;

        Detection det;
        det.label = label(c.classId);
        det.score = c.score;
        det.box   = {x1, y1, x2 - x1, y2 - y1};
        if (_numMasks > 0) det.polygons = maskPolygons(c, output, t);
        result.push_back(std::move(det));
    }
    return result;
}
