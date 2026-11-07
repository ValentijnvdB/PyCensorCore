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
#include "config/general_config.h"

#include "models/yolo/yolo_runner.h"
#include "pipeline/image_pipeline.h"

#include "types/job.h"

#include "video/video_pipeline.h"
#include "video/video_job.h"


namespace py = pybind11;
using json = nlohmann::json;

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

static py::dict detectionToDict(const Detection& d) {
    py::dict out;
    out["label"]     = d.label;
    out["score"]     = d.score;
    out["box"]       = py::make_tuple(d.box[0], d.box[1], d.box[2], d.box[3]);
    py::list polygon;
    for (const auto& p : d.polygon)
        polygon.append(py::make_tuple(p.x, p.y));
    out["polygon"]   = polygon;
    return out;
}

static py::dict eyeToDict(const Eye& e) {
    py::list shape;
    for (const auto& p : e.eyeShape)
        shape.append(py::make_tuple(p.x, p.y));

    py::dict out;
    out["label"] = e.label;
    out["score"] = e.score;
    out["shape"] = shape;
    return out;
}

static py::dict bodyToDict(const Body& d) {
    py::list shape;
    for (const auto& c : d.bodyShape) {
        shape.append(py::make_tuple(c.x, c.y));
    }

    py::dict out;
    out["shape"]     = shape;
    out["score"]     = d.score;
    return out;
}

// ------------------------------------ ProcessedResult -> dict ------------------------------------

static py::object processedResultToDict(const ProcessedResult& r) {
    py::dict out;

    out["image"] = matToNumpy(r.image);

    // output_path
    if (r.output_path.has_value())
        out["output_path"] = r.output_path->string();
    else
        out["output_path"] = py::none();

    // features
    py::list features;
    for (const auto& d : r.features)
        features.append(detectionToDict(d));
    out["features"] = features;

    // bodies (placeholder until YOLO integrated)
    py::list bodies;
    for (const auto& d : r.bodies)
        bodies.append(bodyToDict(d));
    out["bodies"] = bodies;

    py::list eyes;
    for (const auto& e : r.eyes)
        eyes.append(eyeToDict(e));
    out["eyes"] = eyes;

    return out;
}

// ------------------------------------ CensorConfig from Python dict ------------------------------------

static CensorConfig censorConfigFromPyDict(const py::dict& d) {
    return censorConfigFromJson(
        json::parse(py::str(py::module_::import("json").attr("dumps")(d)).cast<std::string>())
    );
}

// ------------------------------------ JobHandle ------------------------------------

struct JobHandle {
    std::shared_ptr<Job>                 job;
    std::future<std::shared_ptr<Job>>    future;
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
    PyYoloModel(const std::string& path, const bool gpu, const int cudaDevice, YoloOptions options)
        : _runner(std::filesystem::path(path).filename().string(), path, Device{gpu, cudaDevice}, std::move(options)) {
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
                         std::vector<int> classes, std::vector<std::string> names, const int imgsz) {
                 YoloOptions o;
                 o.resize         = resizeModeFromString(resize);
                 o.layout         = layoutFromString(layout);
                 o.min_confidence = min_confidence;
                 o.nms_iou        = nms_iou;
                 o.agnostic_nms   = agnostic_nms;
                 o.max_det        = max_det;
                 o.mask_threshold = mask_threshold;
                 o.classes        = std::move(classes);
                 o.names          = std::move(names);
                 o.imgsz          = imgsz;
                 return std::make_unique<PyYoloModel>(path, gpu, cuda_device, std::move(o));
             }),
             py::arg("path"), py::kw_only(),
             py::arg("gpu") = false, py::arg("cuda_device") = 0,
             py::arg("resize") = "letterbox", py::arg("layout") = "auto",
             py::arg("min_confidence") = 0.25f, py::arg("nms_iou") = 0.7f, py::arg("agnostic_nms") = false,
             py::arg("max_det") = 300, py::arg("mask_threshold") = 0.5f,
             py::arg("classes") = std::vector<int>{}, py::arg("names") = std::vector<std::string>{},
             py::arg("imgsz") = 0)
        .def("detect", &PyYoloModel::detect, py::arg("image"), py::arg("size") = 0,
             "Runs the model on a BGR uint8 image. size sets the input size of dynamic-input models.")
        .def_property_readonly("names", [](const PyYoloModel& m) { return m.model().names(); })
        .def_property_readonly("task", [](const PyYoloModel& m) { return toString(m.model().task()); })
        .def_property_readonly("layout", [](const PyYoloModel& m) { return toString(m.model().layout()); })
        .def_property_readonly("dynamic_input", [](const PyYoloModel& m) { return m.model().dynamicInput(); })
        .def_property_readonly("input_size", [](const PyYoloModel& m) {
            const auto s = m.model().inputSize();
            return py::make_tuple(s.width, s.height);
        });

    py::class_<CoreConfig>(m, "CoreConfig")
        .def(py::init<>())
        .def_readwrite("nn_gpu_enabled",                    &CoreConfig::nudenet_gpu_enabled)
        .def_readwrite("nn_cuda_device_id",                 &CoreConfig::nn_cuda_device_id)
        .def_readwrite("hd_gpu_enabled",                    &CoreConfig::hd_gpu_enabled)
        .def_readwrite("hd_cuda_device_id",                 &CoreConfig::hd_cuda_device_id)
        .def_readwrite("ed_gpu_enabled",                    &CoreConfig::ed_gpu_enabled)
        .def_readwrite("ed_cuda_device_id",                 &CoreConfig::ed_cuda_device_id)
        .def_readwrite("debug",                             &CoreConfig::debug)
        .def_readwrite("nudenet_path",                      &CoreConfig::nudenet_path)
        .def_readwrite("hd_model",                          &CoreConfig::hd_model)
        .def_readwrite("ed_model",                          &CoreConfig::ed_model)
        .def_readwrite("nudenet_min_confidence",            &CoreConfig::nudenet_min_confidence)
        .def_readwrite("hd_min_confidence",                 &CoreConfig::hd_min_confidence);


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

            if (!config.is_none())
                job->config = censorConfigFromPyDict(config.cast<py::dict>());

            return job;
        }),
            py::arg("image")            = py::none(),
            py::arg("job_id")           = "",
            py::arg("output_path")      = py::none(),
            py::arg("cache_base_dir")   = py::none(),
            py::arg("config")           = py::none(),
            py::arg("size")             = 640,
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
            [](Job& j, const py::dict& v) {
                j.config = censorConfigFromPyDict(v);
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

    // ------------------------------------ ImagePipeline ------------------------------------
    py::class_<ImagePipeline>(m, "ImagePipeline")
        .def(py::init<CoreConfig, int, char>(),
            py::arg("config"), py::arg("max_workers") = 4, py::arg("mode") = 's')
        .def_property_readonly("config", &ImagePipeline::config)
        .def("start", &ImagePipeline::start)
        .def("stop",  &ImagePipeline::stop)
        .def_property_readonly("is_running", &ImagePipeline::is_running)
        .def("submit", [](ImagePipeline& p, std::shared_ptr<Job> job) {
            return std::make_shared<JobHandle>(JobHandle{ job, p.submit(job) });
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
    py::class_<VideoJob>(m, "VideoJob")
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
            VideoJob job;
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

            if (!config.is_none())
                job.config = censorConfigFromPyDict(config.cast<py::dict>());

            return job;
        }),
            py::arg("video_path"),
            py::arg("output_path"),
            py::arg("avi_path")       = py::none(),
            py::arg("cache_base_dir") = py::none(),
            py::arg("config")         = py::none(),
            py::arg("job_id")         = "",
            py::arg("size")           = 640,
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
            [](VideoJob& j, const py::dict& v) {
                j.config = censorConfigFromPyDict(v);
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
        });

    // ------------------------------------ VideoPipeline ------------------------------------
    py::class_<VideoPipeline>(m, "VideoPipeline")
        .def(py::init<CoreConfig, int, int>(),
            py::arg("config"), py::arg("max_workers") = 4, py::arg("max_concurrent_jobs") = 128)
        .def(py::init([](ImagePipeline* pipeline, int max_concurrent_jobs) {
                // The caller retains ownership; VideoPipeline stores a raw pointer.
                return std::make_unique<VideoPipeline>(pipeline, max_concurrent_jobs);
            }),
            py::arg("pipeline"), py::arg("max_concurrent_jobs") = 128)
        .def("submit", [](VideoPipeline& vp, VideoJob job) {
            // submit() blocks for the full video duration — release the GIL so
            // other Python threads stay responsive.
            py::gil_scoped_release release;
            return vp.submit(std::move(job));
        }, py::arg("job"))
        // __enter__ returns self; the owned ImagePipeline was already started
        // inside the VideoPipeline constructor, so nothing extra is needed here.
        .def("__enter__", [](VideoPipeline& vp) -> VideoPipeline& { return vp; })
        // __exit__ is a no-op in the lambda body; actual cleanup happens when
        // the object is destroyed at the end of the `with` block, which calls
        // ~VideoPipeline() -> ImagePipeline::stop() on any owned pipeline.
        .def("__exit__", [](VideoPipeline&, py::object, py::object, py::object) {});
}
