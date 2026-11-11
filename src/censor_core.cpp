#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <chrono>
#include <filesystem>
#include <future>
#include <thread>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "config/censor_config.h"
#include "config/pipeline_config.h"

#include "models/yolo/yolo_runner.h"
#include "pipeline/image_pipeline.h"

#include "types/job.h"

#include "video/video_pipeline.h"
#include "video/video_job.h"


namespace py = pybind11;
using json = nlohmann::json;

// ------------------------------------ ImagePipeline.graph ------------------------------------

/** Minimal read-only view of an ImagePipeline's model graph: graph.stage(name).polygons. */
struct PyStageInfo {
    std::string name;
    bool        polygons = false;
};

struct PyModelGraph {
    const ImagePipeline* pipeline;

    [[nodiscard]] PyStageInfo stage(const std::string& name) const {
        const auto polygons = pipeline->graph().stagePolygons(name);
        if (!polygons) throw py::key_error("unknown model '" + name + "'");
        return {name, *polygons};
    }
};

// ------------------------------------ numpy <-> cv::Mat ------------------------------------

static cv::Mat numpyToMat(const py::array_t<uint8_t>& array) {
    const py::buffer_info info = array.request();
    if (info.ndim != 3)
        throw std::runtime_error("Image array must be HxWxC (3 dimensions).");
    int h = static_cast<int>(info.shape[0]);
    int w = static_cast<int>(info.shape[1]);
    int c = static_cast<int>(info.shape[2]);
    if (c != 3)
        throw std::runtime_error("Image array must have 3 channels (BGR).");
    // Wraps the numpy buffer — no copy. Mat is only valid while array is alive.
    return {h, w, CV_8UC3, info.ptr};
}

static py::array_t<uint8_t> matToNumpy(const cv::Mat& mat) {
    // Returns a copy so the array owns its data independently of the Mat.
    return py::array_t<uint8_t>(
        { mat.rows, mat.cols, mat.channels() },
        { static_cast<size_t>(mat.step[0]),
          static_cast<size_t>(mat.step[1]),
          sizeof(uint8_t) },
        mat.data
    );
}

// ------------------------------------ Detection -> dict ------------------------------------

static py::list polygonToList(const std::vector<cv::Point>& polygon) {
    py::list out;
    for (const auto& p : polygon) out.append(py::make_tuple(p.x, p.y));
    return out;
}

static py::dict detectionToDict(const Detection& d) {
    py::dict out;
    out["label"]   = d.label;
    out["score"]   = d.score;
    out["box"]     = py::make_tuple(d.box[0], d.box[1], d.box[2], d.box[3]);
    py::list polygons;
    for (const auto& part : d.polygons) polygons.append(polygonToList(part));
    out["polygons"] = polygons;
    return out;
}

/** All detections as one list in pipeline order, with ids, model names and parent ids. */
static py::list detectionsToList(const StageDetections& stages, const std::vector<std::string>& order) {
    std::map<std::pair<std::string, int>, int> ids;
    int next = 0;
    for (const auto& stage : order)
        if (const auto it = stages.find(stage); it != stages.end())
            for (int i = 0; i < static_cast<int>(it->second.size()); ++i) ids[{stage, i}] = next++;

    py::list out;
    for (const auto& stage : order) {
        const auto it = stages.find(stage);
        if (it == stages.end()) continue;
        for (int i = 0; i < static_cast<int>(it->second.size()); ++i) {
            const auto& d = it->second[i];
            py::dict item = detectionToDict(d);
            item["id"]    = ids[{stage, i}];
            item["model"] = stage;
            const auto parent = ids.find({d.parent_stage, d.parent});
            item["parent"] = parent == ids.end() ? py::object(py::none()) : py::object(py::int_(parent->second));
            out.append(item);
        }
    }
    return out;
}

// ------------------------------------ ProcessedResult -> dict ------------------------------------

static py::object processedResultToDict(const ProcessedResult& r) {
    py::dict out;
    out["image"]       = matToNumpy(r.image);
    out["output_path"] = r.output_path ? py::object(py::str(r.output_path->string())) : py::object(py::none());
    out["detections"]  = detectionsToList(r.detections, r.stage_order);
    py::list cached;
    for (const auto& stage : r.stage_order)
        if (std::find(r.cached.begin(), r.cached.end(), stage) != r.cached.end()) cached.append(stage);
    out["cached_models"] = cached;
    return out;
}

// ------------------------------------ CensorConfig from Python dict ------------------------------------

static json pyToJson(const py::object& o) {
    return json::parse(py::str(py::module_::import("json").attr("dumps")(o)).cast<std::string>());
}

static CensorConfig censorConfigFromPyDict(const py::dict& d) {
    return censorConfigFromJson(pyToJson(d));
}

static std::optional<CensorConfig> optionalCensorConfig(const py::object& o) {
    if (o.is_none()) return std::nullopt;
    return censorConfigFromPyDict(o.cast<py::dict>());
}

static PipelineConfig pipelineConfigFromPy(const py::object& models, const py::object& landmarks, const std::string& device,
                                           const py::object& threads) {
    json j;
    j["device"]  = device;
    j["threads"] = pyToJson(threads);
    j["models"] = pyToJson(models);
    if (!landmarks.is_none()) j["landmarks"] = pyToJson(landmarks);
    return pipelineConfigFromJson(j, std::filesystem::current_path());
}

// ------------------------------------ JobHandle ------------------------------------

struct JobHandle {
    std::shared_ptr<Job>                       job;
    // shared, so wait() can be called again and done() still works after wait()
    std::shared_future<std::shared_ptr<Job>>   future;
};

static std::shared_ptr<JobHandle> wait_any(const std::vector<std::shared_ptr<JobHandle>>& handles) {
    while (true) {
        for (auto& h : handles) {
            if (h->future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready)
                return h;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// ------------------------------------ Module ------------------------------------

// ------------------------------------ YoloModel ------------------------------------

/** Python-facing YOLO model: owns a running YoloRunner. */
class PyYoloModel {
public:
    PyYoloModel(const std::string& path, const bool gpu, const int cudaDevice, const int threads, YoloOptions options)
        : _runner(std::filesystem::path(path).filename().string(), path,
                  Device{gpu, cudaDevice, threads > 0 ? threads : (gpu ? 1 : autoThreads(1))}, std::move(options)) {
        _runner.start();
    }
    ~PyYoloModel() { _runner.stop(); }
    PyYoloModel(const PyYoloModel&)            = delete;
    PyYoloModel& operator=(const PyYoloModel&) = delete;

    py::list detect(const py::array_t<uint8_t>& image, const int size) {
        const cv::Mat mat = numpyToMat(image);
        std::vector<Detection> dets;
        {
            py::gil_scoped_release release;
            dets = _runner.detect(mat, size);
        }
        py::list out;
        for (const auto& d : dets) out.append(detectionToDict(d));
        return out;
    }

    [[nodiscard]] const YoloModel& model() const { return _runner.model(); }

private:
    YoloRunner _runner;
};

PYBIND11_MODULE(censor_core, m) {
    m.doc() = "C++ Image & Video Censoring Pipeline";

    // ------------------------------------ Config ------------------------------------

    py::class_<PyYoloModel>(m, "YoloModel", R"doc(
A YOLO ONNX model (YOLOv8/11 or end-to-end YOLOv10/26, detect or segment).

Class names, input size, task and output layout are read from the model;
the keyword arguments override them.
)doc")
        .def(py::init([](const std::string& path, const bool gpu, const int cuda_device,
                         const std::string& resize, const std::string& layout,
                         const float min_confidence, const float nms_iou, const bool agnostic_nms,
                         const int max_det, const float mask_threshold,
                         const py::list& classes, std::vector<std::string> names, const int imgsz,
                         std::map<std::string, std::string> labels, const std::string& label_prefix, const int threads) {
                 YoloOptions o;
                 o.resize         = resizeModeFromString(resize);
                 o.layout         = layoutFromString(layout);
                 o.min_confidence = min_confidence;
                 o.nms_iou        = nms_iou;
                 o.agnostic_nms   = agnostic_nms;
                 o.max_det        = max_det;
                 o.mask_threshold = mask_threshold;
                 for (const auto& c : classes) {
                     if (py::isinstance<py::str>(c)) o.class_names.push_back(c.cast<std::string>());
                     else o.classes.push_back(c.cast<int>());
                 }
                 o.label_map      = std::move(labels);
                 o.label_prefix   = label_prefix;
                 o.names          = std::move(names);
                 o.imgsz          = imgsz;
                 return std::make_unique<PyYoloModel>(path, gpu, cuda_device, threads, std::move(o));
             }),
             py::arg("path"), py::kw_only(),
             py::arg("gpu") = false, py::arg("cuda_device") = 0,
             py::arg("resize") = "letterbox", py::arg("layout") = "auto",
             py::arg("min_confidence") = 0.25f, py::arg("nms_iou") = 0.7f, py::arg("agnostic_nms") = false,
             py::arg("max_det") = 300, py::arg("mask_threshold") = 0.5f,
             py::arg("classes") = py::list(), py::arg("names") = std::vector<std::string>{},
             py::arg("imgsz") = 0, py::arg("labels") = std::map<std::string, std::string>{},
             py::arg("label_prefix") = "", py::arg("threads") = 0)
        .def("detect", &PyYoloModel::detect, py::arg("image"), py::arg("size") = 0,
             "Runs the model on a BGR uint8 image. size sets the input size of dynamic-input models.")
        .def_property_readonly("names", [](const PyYoloModel& m) { return m.model().names(); })
        .def_property_readonly("labels", [](const PyYoloModel& m) { return m.model().outputLabels(); })
        .def_property_readonly("task", [](const PyYoloModel& m) { return toString(m.model().task()); })
        .def_property_readonly("layout", [](const PyYoloModel& m) { return toString(m.model().layout()); })
        .def_property_readonly("dynamic_input", [](const PyYoloModel& m) { return m.model().dynamicInput(); })
        .def_property_readonly("input_size", [](const PyYoloModel& m) {
            const auto s = m.model().inputSize();
            return py::make_tuple(s.width, s.height);
        });

    // ------------------------------------ Job ------------------------------------
    py::class_<Job, std::shared_ptr<Job>>(m, "Job")
        .def(py::init([](
            const py::object&  image,
            const std::string& job_id,
            const py::object&  output_path,
            const py::object&  cache_base_dir,
            const py::object&  config,
            const int          size,
            const double       timestamp,
            const bool         early_exit,
            const bool         override_cache,
            const bool         skip_existing,
            const bool         use_cache
        ) {
            auto job = std::make_shared<Job>();

            // image: np.ndarray or str/path
            if (py::isinstance<py::array>(image))
                job->image = numpyToMat(image.cast<py::array_t<uint8_t>>()).clone();
            else if (!image.is_none())
                job->input_path = py::str(image).cast<std::string>();

            job->job_id = job_id.empty()
                ? py::str(py::module_::import("uuid").attr("uuid4")()).cast<std::string>()
                : job_id;

            job->timestamp        = timestamp;
            job->earlyExit       = early_exit;
            job->overrideCache   = override_cache;
            job->skipExisting    = skip_existing;
            job->useCache        = use_cache;
            job->size             = size;

            if (!output_path.is_none())
                job->outputPath = std::filesystem::path(py::str(output_path).cast<std::string>());

            if (!cache_base_dir.is_none())
                job->cacheBaseDir = std::filesystem::path(py::str(cache_base_dir).cast<std::string>());

            job->config = optionalCensorConfig(config);

            return job;
        }),
            py::arg("image")            = py::none(),
            py::arg("job_id")           = "",
            py::arg("output_path")      = py::none(),
            py::arg("cache_base_dir")   = py::none(),
            py::arg("config")           = py::none(),
            py::arg("size")             = 0,
            py::arg("timestamp")        = 0.0,
            py::arg("early_exit")       = false,
            py::arg("override_cache")   = false,
            py::arg("skip_existing")    = false,
            py::arg("use_cache")        = true
        )
        .def_property("image",
            [](const Job& j) -> py::object {
                if (j.image.empty()) return py::none();
                return matToNumpy(j.image);
            },
            [](Job& j, const py::object& image) {
                if (py::isinstance<py::array>(image))
                    j.image = numpyToMat(image.cast<py::array_t<uint8_t>>()).clone();
                else if (!image.is_none())
                    j.image = cv::imread(py::str(image).cast<std::string>());
            })
        .def_property("output_path",
            [](const Job& j) -> py::object {
                return j.outputPath ? py::cast(j.outputPath->string()) : py::none();
            },
            [](Job& j, py::object v) {
                j.outputPath = v.is_none()
                    ? std::nullopt
                    : std::optional<std::filesystem::path>(py::str(v).cast<std::string>());
            })
        .def_property("cache_base_dir",
            [](const Job& j) -> py::object {
                return j.cacheBaseDir ? py::cast(j.cacheBaseDir->string()) : py::none();
            },
            [](Job& j, py::object v) {
                j.cacheBaseDir = v.is_none()
                    ? std::nullopt
                    : std::optional<std::filesystem::path>(py::str(v).cast<std::string>());
            })
        .def_property("config",
            [](const Job&) -> py::object {
                return py::none();  // CensorConfig is opaque on the Python side
            },
            [](Job& j, const py::object& v) {
                j.config = optionalCensorConfig(v);
            })
        .def_readwrite("job_id",           &Job::job_id)
        .def_readwrite("size",             &Job::size)
        .def_readwrite("timestamp",        &Job::timestamp)
        .def_readwrite("early_exit",       &Job::earlyExit)
        .def_readwrite("override_cache",   &Job::overrideCache)
        .def_readwrite("skip_existing",    &Job::skipExisting)
        .def_readwrite("use_cache",        &Job::useCache)
        // read-only results
        .def_readonly("success",  &Job::success)
        .def_readonly("skipped",  &Job::skipped)
        .def_readonly("error",    &Job::error)
        .def_property_readonly("result", [](const Job& j) -> py::object {
            if (!j.result.has_value()) return py::none();
            return processedResultToDict(j.result.value());
        })
        .def_property_readonly("cancelled", [](const Job& j) {
            return j.cancelled.load();
        })
        .def("cancel", [](Job& j) { j.cancelled.store(true); });

    // ------------------------------------ JobHandle ------------------------------------
    py::class_<JobHandle, std::shared_ptr<JobHandle>>(m, "JobHandle")
        .def_readonly("job", &JobHandle::job)
        .def("wait", [](JobHandle& h) {
            py::gil_scoped_release release;
            h.future.get();
            return h.job;
        })
        .def("done", [](JobHandle& h) {
            return h.future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
        });

    // ------------------------------------ ModelGraph (view) ------------------------------------
    py::class_<PyStageInfo>(m, "StageInfo", "One stage (model) of the pipeline.")
        .def_readonly("name",     &PyStageInfo::name)
        .def_readonly("polygons", &PyStageInfo::polygons,
             "True if the stage outputs polygons (a segmentation model or the landmark stage).")
        .def("__repr__", [](const PyStageInfo& s) {
            return "StageInfo(name='" + s.name + "', polygons=" + (s.polygons ? "True" : "False") + ")";
        });

    py::class_<PyModelGraph>(m, "ModelGraph", "Read-only view of the models of an ImagePipeline.")
        .def("stage", &PyModelGraph::stage, py::arg("name"),
             "The stage of a model name (a value of ImagePipeline.labels); KeyError if unknown.");

    // ------------------------------------ ImagePipeline ------------------------------------
    py::class_<ImagePipeline>(m, "ImagePipeline", R"doc(
Runs the configured models and censors images.

Load the models from a pipeline.yml with ImagePipeline.from_yaml(path), or pass
the same structure directly: ImagePipeline(models=[{...}], landmarks={...}).
)doc")
        .def(py::init([](const py::list& models, const py::object& landmarks, const std::string& device,
                         const int max_workers, const char mode, const py::object& threads) {
                 return std::make_unique<ImagePipeline>(pipelineConfigFromPy(models, landmarks, device, threads),
                                                        max_workers, mode);
             }),
             py::arg("models"), py::arg("landmarks") = py::none(), py::arg("device") = "cpu",
             py::arg("max_workers") = 4, py::arg("mode") = 's', py::arg("threads") = "auto")
        .def_static("from_yaml", [](const std::string& path, const int max_workers, const char mode) {
                 return std::make_unique<ImagePipeline>(loadPipelineConfig(path), max_workers, mode);
             },
             py::arg("path"), py::arg("max_workers") = 4, py::arg("mode") = 's',
             "Loads the models listed in a pipeline.yml; relative paths are relative to the file.")
        .def_property_readonly("models", [](const ImagePipeline& p) { return p.graph().stageNames(); },
             "Stage names in pipeline order ('landmarks' last, if configured).")
        .def_property_readonly("labels", [](const ImagePipeline& p) { return p.graph().labels(); },
             "Every label the pipeline can produce, mapped to the model that produces it.")
        .def_property_readonly("graph",
             py::cpp_function([](const ImagePipeline& p) { return PyModelGraph{&p}; }, py::keep_alive<0, 1>()),
             "The model graph: graph.stage(model_name).polygons.")
        .def("start", &ImagePipeline::start)
        .def("stop",  &ImagePipeline::stop)
        .def_property_readonly("is_running", &ImagePipeline::is_running)
        .def("submit", [](ImagePipeline& p, std::shared_ptr<Job> job) {
            return std::make_shared<JobHandle>(JobHandle{ job, p.submit(job).share() });
        }, py::arg("job"))
        .def("process_batch", [](ImagePipeline& p, std::vector<std::shared_ptr<Job>> jobs) {
            std::vector<std::future<std::shared_ptr<Job>>> futures;
            futures.reserve(jobs.size());
            for (auto& job : jobs)
                futures.push_back(p.submit(job));
            {
                py::gil_scoped_release release;
                for (auto& f : futures) f.get();
            }
            return jobs;
        }, py::arg("jobs"))
        .def("__enter__", [](ImagePipeline& p) -> ImagePipeline& {
            p.start();
            return p;
        })
        .def("__exit__", [](ImagePipeline& p, py::object, py::object, py::object) {
            p.stop();
        });


    // ------------------------------------ Helpers ------------------------------------
    m.def("load_censor_config", [](const std::string& path) {
        const json j = readConfigFile(path);
        censorConfigFromJson(j);  // validate now so errors/warnings point at the file
        return py::module_::import("json").attr("loads")(j.dump());
    }, py::arg("path"));
    m.def("wait_any", [](std::vector<std::shared_ptr<JobHandle>> handles) {
        py::gil_scoped_release release;
        return wait_any(handles);
    }, py::arg("handles"));

    // ------------------------------------ VideoJob ------------------------------------
    py::class_<VideoJob, std::shared_ptr<VideoJob>>(m, "VideoJob")
        .def(py::init([](
            const std::string& video_path,
            const std::string& output_path,
            const py::object&  avi_path,
            const py::object&  cache_base_dir,
            const py::object&  config,
            const std::string& job_id,
            const int          size,
            const double       censor_fps,
            const bool         early_exit,
            const bool         override_cache,
            const bool         skip_existing,
            const bool         use_cache
        ) {
            auto ptr = std::make_shared<VideoJob>();
            VideoJob& job = *ptr;
            job.video_path  = video_path;
            job.output_path = output_path;

            job.job_id = job_id.empty()
                ? py::str(py::module_::import("uuid").attr("uuid4")()).cast<std::string>()
                : job_id;

            job.size           = size;
            job.censor_fps     = censor_fps;
            job.early_exit     = early_exit;
            job.override_cache = override_cache;
            job.skip_existing  = skip_existing;
            job.use_cache      = use_cache;

            if (!avi_path.is_none())
                job.avi_path = std::filesystem::path(py::str(avi_path).cast<std::string>());

            if (!cache_base_dir.is_none())
                job.cache_base_dir = std::filesystem::path(py::str(cache_base_dir).cast<std::string>());

            job.config = optionalCensorConfig(config);

            return ptr;
        }),
            py::arg("video_path"),
            py::arg("output_path"),
            py::arg("avi_path")       = py::none(),
            py::arg("cache_base_dir") = py::none(),
            py::arg("config")         = py::none(),
            py::arg("job_id")         = "",
            py::arg("size")           = 0,
            py::arg("censor_fps")     = 15,
            py::arg("early_exit")     = false,
            py::arg("override_cache") = false,
            py::arg("skip_existing")  = false,
            py::arg("use_cache")      = true
        )
        // ------------------------------------ input properties ------------------------------------
        .def_property("video_path",
            [](const VideoJob& j) { return j.video_path.string(); },
            [](VideoJob& j, const std::string& v) { j.video_path = v; })
        .def_property("output_path",
            [](const VideoJob& j) { return j.output_path.string(); },
            [](VideoJob& j, const std::string& v) { j.output_path = v; })
        .def_property("avi_path",
            [](const VideoJob& j) -> py::object {
                return j.avi_path ? py::cast(j.avi_path->string()) : py::none();
            },
            [](VideoJob& j, py::object v) {
                j.avi_path = v.is_none()
                    ? std::nullopt
                    : std::optional<std::filesystem::path>(py::str(v).cast<std::string>());
            })
        .def_property("cache_base_dir",
            [](const VideoJob& j) -> py::object {
                return j.cache_base_dir ? py::cast(j.cache_base_dir->string()) : py::none();
            },
            [](VideoJob& j, py::object v) {
                j.cache_base_dir = v.is_none()
                    ? std::nullopt
                    : std::optional<std::filesystem::path>(py::str(v).cast<std::string>());
            })
        .def_property("config",
            [](const VideoJob&) -> py::object {
                return py::none();  // CensorConfig is opaque on the Python side
            },
            [](VideoJob& j, const py::object& v) {
                j.config = optionalCensorConfig(v);
            })
        .def_readwrite("job_id",          &VideoJob::job_id)
        .def_readwrite("size",            &VideoJob::size)
        .def_readwrite("censor_fps",      &VideoJob::censor_fps)
        .def_readwrite("early_exit",      &VideoJob::early_exit)
        .def_readwrite("override_cache",  &VideoJob::override_cache)
        .def_readwrite("skip_existing",   &VideoJob::skip_existing)
        .def_readwrite("use_cache",       &VideoJob::use_cache)
        // ------------------------------------ read-only result fields ------------------------------------
        .def_readonly("success",  &VideoJob::success)
        .def_readonly("skipped",  &VideoJob::skipped)
        .def_readonly("error",    &VideoJob::error)
        .def_property_readonly("result", [](const VideoJob& j) -> py::object {
            // result holds the final output path on success
            return j.result ? py::cast(j.result->string()) : py::none();
        })
        // ------------------------------------ progress and cancel (thread-safe) ------------------------------------
        .def_property_readonly("phase", [](const VideoJob& j) -> py::object {
            const char* name = toString(j.phase.load());
            return name ? py::cast(std::string(name)) : py::none();
        }, "None before the job starts, then 'detecting', 'censoring', 'encoding' and 'done' "
           "(also after an error or cancel).")
        .def_property_readonly("frames_done", [](const VideoJob& j) { return j.frames_done.load(); },
             "Frames finished in the current phase.")
        .def_property_readonly("frames_total", [](const VideoJob& j) { return j.frames_total.load(); },
             "Frames in the current phase: frames that need detection, or all frames when censoring; "
             "0 when unknown (encoding) or nothing to do.")
        .def_property_readonly("cancelled", [](const VideoJob& j) { return j.cancelled.load(); })
        .def("cancel", [](VideoJob& j) { j.cancel(); },
             "Stop the job as soon as possible, also while it runs; it then fails with error 'cancelled'.");

    // ------------------------------------ VideoPipeline ------------------------------------
    py::class_<VideoPipeline>(m, "VideoPipeline")
        .def_static("from_yaml", [](const std::string& path, const int max_workers, const int max_concurrent_jobs,
                                    const char mode) {
                 return std::make_unique<VideoPipeline>(loadPipelineConfig(path), max_workers, max_concurrent_jobs, mode);
             },
             py::arg("path"), py::arg("max_workers") = 4, py::arg("max_concurrent_jobs") = 128, py::arg("mode") = 's',
             "Creates (and starts) its own ImagePipeline from a pipeline.yml.")
        .def(py::init([](ImagePipeline* pipeline, int max_concurrent_jobs) {
                // The caller retains ownership; VideoPipeline stores a raw pointer.
                return std::make_unique<VideoPipeline>(pipeline, max_concurrent_jobs);
            }),
            py::arg("pipeline"), py::arg("max_concurrent_jobs") = 128)
        .def("submit", [](const VideoPipeline& vp, const std::shared_ptr<VideoJob>& job) {
            // submit() blocks for the full video duration — release the GIL so other
            // Python threads can read the job's progress or cancel it meanwhile.
            {
                py::gil_scoped_release release;
                vp.submit(*job);
            }
            return job;  // the same object, filled in
        }, py::arg("job"))
        // __enter__ returns self; the owned ImagePipeline was already started
        // inside the VideoPipeline constructor, so nothing extra is needed here.
        .def("__enter__", [](VideoPipeline& vp) -> VideoPipeline& { return vp; })
        // __exit__ is a no-op in the lambda body; actual cleanup happens when
        // the object is destroyed at the end of the `with` block, which calls
        // ~VideoPipeline() -> ImagePipeline::stop() on any owned pipeline.
        .def("__exit__", [](VideoPipeline&, py::object, py::object, py::object) {});
}
