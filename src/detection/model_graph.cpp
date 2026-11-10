#include "model_graph.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "../config/config_utils.h"
#include "../models/eye_detection/ed_postprocess.h"
#include "../models/eye_detection/eye_detection.h"
#include "../models/yolo/yolo_runner.h"
#include "../types/job.h"

// ============================================================================
//  Stage
// ============================================================================

struct ModelGraph::Stage {
    std::string                        name;
    std::unique_ptr<YoloRunner>        yolo;        // YOLO stage
    std::unique_ptr<InferenceWorker>   landmarks;   // landmark stage
    std::vector<std::string>           run_on;      // YOLO cascade: parent labels
    float                              crop_padding = 0.f;
    std::map<std::string, std::string> eye_labels;  // landmarks: face label -> eye label
    float                              min_face_score = 0.f;

    std::vector<std::string>           outputs;     // labels it produces
    bool                               polygons = false;
    std::vector<std::string>           parents;     // stages whose detections it needs
    std::string                        baseFingerprint;
    bool                               dynamicInput = false;  // result depends on the job's input size
    int                                defaultSize  = 0;      // input size when the job asks for none
};

struct ModelGraph::Pending {
    // YOLO: one request per crop (one for whole-image stages)
    std::vector<YoloRunner::Pending> yolo;
    struct Crop { std::string parentStage; int parent; cv::Point offset; };
    std::vector<Crop>                crops;
    // Landmarks: one batch request
    std::future<InferenceResult>     batch;
    struct Face { std::string parentStage; int parent; cv::Rect rect; std::string eyeLabel; float score; };
    std::vector<Face>                faces;
};

// ============================================================================
//  Helpers
// ============================================================================

namespace {

std::string hex(const uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

uint64_t fnv(const std::string& s, uint64_t h = 14695981039346656037ULL) {
    for (const unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

/** Size plus the first and last MiB: cheap, and changes whenever the model is replaced. */
std::string fileFingerprint(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "missing";
    f.seekg(0, std::ios::end);
    const auto size = static_cast<int64_t>(f.tellg());
    constexpr int64_t kChunk = 1 << 20;
    std::string head(static_cast<size_t>(std::min(size, kChunk)), '\0');
    f.seekg(0);
    f.read(head.data(), static_cast<std::streamsize>(head.size()));
    std::string tail(static_cast<size_t>(std::min(size, kChunk)), '\0');
    f.seekg(std::max<int64_t>(0, size - kChunk));
    f.read(tail.data(), static_cast<std::streamsize>(tail.size()));
    return std::to_string(size) + ":" + hex(fnv(tail, fnv(head)));
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (const auto& s : v) out += s + ",";
    return out;
}

cv::Rect boxToRect(const std::array<float, 4>& box) {
    return {static_cast<int>(box[0]), static_cast<int>(box[1]), static_cast<int>(box[2]), static_cast<int>(box[3])};
}

bool contains(const std::vector<std::string>& v, const std::string& x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

} // namespace

// ============================================================================
//  Construction
// ============================================================================

ModelGraph::ModelGraph(const PipelineConfig& config, const bool parallel) : _parallel(parallel) {
    // ------------------------------------ stages ------------------------------------
    for (const auto& m : config.models) {
        auto s  = std::make_unique<Stage>();
        s->name = m.name;
        s->yolo = std::make_unique<YoloRunner>(m.name, m.path, m.device, m.options);
        const auto& model = s->yolo->model();

        s->outputs = model.outputLabels();
        if (s->outputs.empty())
            throw std::runtime_error("model '" + m.name + "' has no class names; list them with names: [...]");
        s->polygons     = model.task() == YoloTask::Segment;
        s->run_on       = m.run_on;
        s->crop_padding = m.crop_padding;
        s->dynamicInput = model.dynamicInput() && m.run_on.empty();
        s->defaultSize  = std::max(model.inputSize().width, model.inputSize().height);

        const auto& o = model.options();
        std::ostringstream fp;
        fp << "yolo|" << fileFingerprint(m.path) << "|" << toString(o.resize) << "|" << toString(model.layout())
           << "|" << model.inputSize().width << "x" << model.inputSize().height << "|" << o.min_confidence
           << "|" << o.nms_iou << "|" << o.agnostic_nms << "|" << o.max_det << "|" << o.mask_threshold
           << "|" << join(model.names()) << "|" << join(s->outputs) << "|" << join(m.run_on) << "|" << m.crop_padding;
        s->baseFingerprint = fp.str();
        _stages.push_back(std::move(s));
    }

    if (config.landmarks) {
        const auto& l = *config.landmarks;
        auto s = std::make_unique<Stage>();
        s->name      = LANDMARKS_STAGE;
        s->landmarks = std::make_unique<InferenceWorker>(std::make_unique<OnnxSession>(l.path, l.device, LANDMARKS_STAGE));
        s->eye_labels     = l.run_on;
        s->min_face_score = l.min_face_score;
        s->polygons       = true;
        std::ostringstream fp;
        fp << "landmarks|" << fileFingerprint(l.path) << "|" << l.min_face_score << "|";
        for (const auto& [face, eye] : l.run_on) {
            if (!contains(s->outputs, eye)) s->outputs.push_back(eye);
            fp << face << ">" << eye << ",";
        }
        s->baseFingerprint = fp.str();
        _stages.push_back(std::move(s));
    }

    for (const auto& s : _stages) _order.push_back(s->name);

    // ------------------------------------ labels ------------------------------------
    for (const auto& s : _stages) {
        for (const auto& label : s->outputs) {
            const auto [it, inserted] = _labelOwner.emplace(label, s->name);
            if (!inserted)
                throw std::runtime_error("label '" + label + "' is produced by both '" + it->second + "' and '"
                                         + s->name + "'; rename one with labels: or label_prefix:");
        }
    }

    std::vector<std::string> allLabels;
    for (const auto& [label, _] : _labelOwner) allLabels.push_back(label);

    // ------------------------------------ parents ------------------------------------
    for (const auto& s : _stages) {
        std::vector<std::string> inputs = s->run_on;
        for (const auto& [face, _] : s->eye_labels) inputs.push_back(face);
        for (const auto& label : inputs) {
            const auto it = _labelOwner.find(label);
            if (it == _labelOwner.end())
                throw std::runtime_error("stage '" + s->name + "' runs on label '" + label
                                         + "', which no model produces" + didYouMean(label, allLabels));
            if (it->second == s->name)
                throw std::runtime_error("model '" + s->name + "' cannot run on its own label '" + label + "'");
            if (!contains(s->parents, it->second)) s->parents.push_back(it->second);
        }
    }

    // ------------------------------------ dependency order ------------------------------------
    std::set<std::string> placed;
    while (_topo.size() < _stages.size()) {
        bool progress = false;
        for (const auto& s : _stages) {
            if (placed.count(s->name)) continue;
            if (std::all_of(s->parents.begin(), s->parents.end(), [&](const auto& p) { return placed.count(p) > 0; })) {
                _topo.push_back(s->name);
                placed.insert(s->name);
                progress = true;
            }
        }
        if (!progress) throw std::runtime_error("the models' run_on settings form a cycle");
    }
}

ModelGraph::~ModelGraph() = default;

void ModelGraph::start() {
    for (const auto& s : _stages) {
        if (s->yolo) s->yolo->start();
        if (s->landmarks) s->landmarks->start();
    }
}

void ModelGraph::stop() {
    for (const auto& s : _stages) {
        if (s->yolo) s->yolo->stop();
        if (s->landmarks) s->landmarks->stop();
    }
}

std::optional<bool> ModelGraph::stagePolygons(const std::string& name) const {
    for (const auto& s : _stages)
        if (s->name == name) return s->polygons;
    return std::nullopt;
}

const ModelGraph::Stage& ModelGraph::stage(const std::string& name) const {
    for (const auto& s : _stages)
        if (s->name == name) return *s;
    throw std::logic_error("unknown stage " + name);
}

// ============================================================================
//  Fingerprints
// ============================================================================

std::string ModelGraph::fingerprint(const Stage& s, const int size) const {
    std::string text = s.baseFingerprint;
    if (s.dynamicInput) text += "|size=" + std::to_string(size > 0 ? size : s.defaultSize);
    for (const auto& p : s.parents) text += "|" + fingerprint(stage(p), size);
    return hex(fnv(text));
}

std::map<std::string, std::string> ModelGraph::fingerprints(const int size) const {
    std::map<std::string, std::string> out;
    for (const auto& s : _stages) out[s->name] = fingerprint(*s, size);
    return out;
}

// ============================================================================
//  Planning
// ============================================================================

ModelGraph::Plan ModelGraph::plan(const CensorConfig* config) const {
    Plan plan;
    if (!config) {
        plan.stages = _topo;
        return plan;
    }

    std::set<std::string> needed;
    const std::function<void(const std::string&)> require = [&](const std::string& name) {
        if (!needed.insert(name).second) return;
        for (const auto& p : stage(name).parents) require(p);
    };

    std::set<std::string> clipTargets;
    for (const auto& [label, box] : config->features_to_censor) {
        if (const auto it = _labelOwner.find(label); it != _labelOwner.end()) require(it->second);
        clipTargets.insert(box.clip_to.begin(), box.clip_to.end());
    }

    std::set<std::string> clipStages;
    for (const auto& target : clipTargets)
        if (const auto it = _labelOwner.find(target); it != _labelOwner.end()) clipStages.insert(it->second);

    for (const auto& name : _topo) {
        if (!clipStages.count(name) || needed.count(name)) continue;
        if (_parallel || !stage(name).parents.empty()) require(name);
        else plan.lazy.push_back(name);
    }

    for (const auto& name : _topo)
        if (needed.count(name)) plan.stages.push_back(name);
    return plan;
}

bool ModelGraph::lazyNeeded(const Stage& s, const StageDetections& dets, const CensorConfig* config) const {
    if (!config) return false;
    for (const auto& [_, list] : dets) {
        for (const auto& d : list) {
            const auto it = config->features_to_censor.find(d.label);
            if (it == config->features_to_censor.end() || d.score < it->second.min_probability) continue;
            for (const auto& target : it->second.clip_to)
                if (contains(s.outputs, target)) return true;
        }
    }
    return false;
}

std::vector<std::string> ModelGraph::missing(const Plan& plan, const StageDetections& dets,
                                             const CensorConfig* config) const {
    std::vector<std::string> out;
    for (const auto& name : plan.stages)
        if (!dets.count(name)) out.push_back(name);
    for (const auto& name : plan.lazy)
        if (!dets.count(name) && lazyNeeded(stage(name), dets, config)) out.push_back(name);
    return out;
}

// ============================================================================
//  Validation
// ============================================================================

void ModelGraph::validate(const CensorConfig& config) const {
    std::vector<std::string> allLabels;
    for (const auto& [label, _] : _labelOwner) allLabels.push_back(label);

    for (const auto& [label, box] : config.features_to_censor) {
        const auto owner = _labelOwner.find(label);
        if (owner == _labelOwner.end()) {
            std::lock_guard lock(_warnMutex);
            if (_warned.insert(label).second)
                logConfigWarning("No model produces label '" + label + "'" + didYouMean(label, allLabels)
                                 + "; it is never censored.");
            continue;
        }
        if (box.shape == MASK && !stage(owner->second).polygons)
            throw std::runtime_error("shape MASK for '" + label + "' needs a segmentation model, but '"
                                     + owner->second + "' is a detect model");

        for (const auto& target : box.clip_to) {
            const auto t = _labelOwner.find(target);
            if (t == _labelOwner.end())
                throw std::runtime_error("clip_to of '" + label + "': no model produces label '" + target + "'"
                                         + didYouMean(target, allLabels));
            if (!stage(t->second).polygons)
                throw std::runtime_error("clip_to of '" + label + "': '" + target + "' comes from detect model '"
                                         + t->second + "'; clip_to needs a segmentation model");
        }
    }
}

// ============================================================================
//  Execution
// ============================================================================

ModelGraph::Pending ModelGraph::submit(const Stage& s, const Job& job, const StageDetections& dets) const {
    Pending p;
    const cv::Rect imageRect({0, 0}, job.image.size());

    if (s.yolo && s.run_on.empty()) {
        p.yolo.push_back(s.yolo->submit(job.image, job.size));
        p.crops.push_back({"", -1, {0, 0}});
        return p;
    }

    if (s.yolo) {
        // Cascade: run on a padded crop of every parent detection with a run_on label.
        for (const auto& parentName : s.parents) {
            const auto& parentDets = dets.at(parentName);
            for (int i = 0; i < static_cast<int>(parentDets.size()); ++i) {
                const auto& d = parentDets[i];
                if (!contains(s.run_on, d.label)) continue;
                const float padX = d.box[2] * s.crop_padding / 2.f;
                const float padY = d.box[3] * s.crop_padding / 2.f;
                const cv::Point tl(static_cast<int>(std::floor(d.box[0] - padX)), static_cast<int>(std::floor(d.box[1] - padY)));
                const cv::Point br(static_cast<int>(std::ceil(d.box[0] + d.box[2] + padX)),
                                   static_cast<int>(std::ceil(d.box[1] + d.box[3] + padY)));
                const cv::Rect rect = cv::Rect(tl, br) & imageRect;
                if (rect.width < 2 || rect.height < 2) continue;
                p.yolo.push_back(s.yolo->submit(job.image(rect), 0));
                p.crops.push_back({parentName, i, rect.tl()});
            }
        }
        return p;
    }

    // Landmarks: one batch with a crop of every face that has an eye label.
    std::vector<InferenceInput> inputs;
    for (const auto& [faceLabel, eyeLabel] : s.eye_labels) {
        const auto& owner = _labelOwner.at(faceLabel);
        const auto& faces = dets.at(owner);
        for (int i = 0; i < static_cast<int>(faces.size()); ++i) {
            const auto& f = faces[i];
            if (f.label != faceLabel || f.score < s.min_face_score) continue;
            const cv::Rect rect = boxToRect(f.box) & imageRect;
            if (rect.empty()) continue;
            FaceCrop crop = preprocessFaceCrop(job.image(rect), rect);
            inputs.push_back({std::move(crop.inputData), crop.inputShape});
            p.faces.push_back({owner, i, rect, eyeLabel, f.score});
        }
    }
    if (!inputs.empty()) p.batch = s.landmarks->submit(std::move(inputs));
    return p;
}

std::vector<Detection> ModelGraph::collect(const Stage& s, Pending& p) const {
    std::vector<Detection> out;

    if (s.yolo) {
        for (size_t i = 0; i < p.yolo.size(); ++i) {
            auto dets = s.yolo->collect(p.yolo[i]);
            const auto& crop = p.crops[i];
            for (auto& d : dets) {
                d.box[0] += static_cast<float>(crop.offset.x);
                d.box[1] += static_cast<float>(crop.offset.y);
                for (auto& part : d.polygons)
                    for (auto& pt : part) pt += crop.offset;
                d.parent_stage = crop.parentStage;
                d.parent       = crop.parent;
                out.push_back(std::move(d));
            }
        }
        return out;
    }

    if (p.faces.empty()) return out;
    InferenceResult result = p.batch.get();
    if (result.error) throw std::runtime_error("[" + s.name + "] " + *result.error);
    if (result.outputs.size() != p.faces.size())
        throw std::runtime_error("[" + s.name + "] expected " + std::to_string(p.faces.size()) + " outputs");

    for (size_t i = 0; i < p.faces.size(); ++i) {
        const auto& f = p.faces[i];
        Eye eye = postprocessED(result.outputs[i], f.rect, f.eyeLabel, f.score);
        if (eye.eyeShape.empty()) continue;
        const cv::Rect r = cv::boundingRect(eye.eyeShape);
        Detection d;
        d.label        = f.eyeLabel;
        d.score        = f.score;
        d.box          = {static_cast<float>(r.x), static_cast<float>(r.y),
                          static_cast<float>(r.width), static_cast<float>(r.height)};
        d.polygons     = {std::move(eye.eyeShape)};
        d.parent_stage = f.parentStage;
        d.parent       = f.parent;
        out.push_back(std::move(d));
    }
    return out;
}

std::vector<std::string> ModelGraph::run(const Job& job, StageDetections& dets, const Plan& plan,
                                         const CensorConfig* config) const {
    std::vector<std::string> ran;

    const auto runWave = [&](const std::vector<std::string>& wave) {
        if (_parallel) {
            std::vector<Pending> pending;
            for (const auto& name : wave) pending.push_back(submit(stage(name), job, dets));
            for (size_t i = 0; i < wave.size(); ++i) dets[wave[i]] = collect(stage(wave[i]), pending[i]);
        } else {
            for (const auto& name : wave) {
                auto pending = submit(stage(name), job, dets);
                dets[name] = collect(stage(name), pending);
            }
        }
        ran.insert(ran.end(), wave.begin(), wave.end());
    };

    std::vector<std::string> todo;
    for (const auto& name : plan.stages)
        if (!dets.count(name)) todo.push_back(name);

    while (!todo.empty()) {
        if (job.cancelled.load()) return ran;
        std::vector<std::string> wave, rest;
        for (const auto& name : todo) {
            const auto& parents = stage(name).parents;
            const bool ready = std::all_of(parents.begin(), parents.end(), [&](const auto& p) { return dets.count(p) > 0; });
            (ready ? wave : rest).push_back(name);
        }
        if (wave.empty()) throw std::logic_error("ModelGraph: a planned stage is missing its parent");
        runWave(wave);
        todo = std::move(rest);
    }

    for (const auto& name : plan.lazy) {
        if (job.cancelled.load()) return ran;
        if (!dets.count(name) && lazyNeeded(stage(name), dets, config)) runWave({name});
    }
    return ran;
}
