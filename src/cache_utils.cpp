#include "cache_utils.h"


constexpr uint32_t IMG_CACHE_MAGIC    = 0x56494D47u;
constexpr uint32_t IMG_CACHE_VERSION  = 4u;  // 3: Eye.score, people-only bodies; 4: Detection.polygon

constexpr uint32_t VID_CACHE_MAGIC    = 0x56434348u;
constexpr uint32_t VID_CACHE_VERSION  = 4u;

// ── RAII FILE guard ───────────────────────────────────────────────────────────

struct FileGuard {
    std::FILE *f = nullptr;
    explicit FileGuard(const char *path, const char *mode) : f(std::fopen(path, mode)) {}
    ~FileGuard() { if (f) std::fclose(f); }
    explicit operator bool() const { return f != nullptr; }
    FileGuard(const FileGuard &)            = delete;
    FileGuard &operator=(const FileGuard &) = delete;
};

// ── Low-level write helpers ───────────────────────────────────────────────────

template<typename T>
static void writeRaw(std::FILE *f, const T &v) {
    std::fwrite(&v, sizeof(T), 1, f);
}

static void writeString(std::FILE *f, const std::string &s) {
    auto len = static_cast<uint32_t>(s.size());
    writeRaw(f, len);
    if (len) std::fwrite(s.data(), 1, len, f);
}

static void writePolygon(std::FILE *f, const std::vector<cv::Point> &poly) {
    writeRaw(f, static_cast<uint32_t>(poly.size()));
    for (const auto &pt : poly) {
        writeRaw(f, static_cast<int32_t>(pt.x));
        writeRaw(f, static_cast<int32_t>(pt.y));
    }
}

static void writeDetection(std::FILE *f, const Detection &d) {
    writeString(f, d.label);
    writeRaw(f, d.score);
    std::fwrite(d.box.data(), sizeof(float), 4, f);
    writePolygon(f, d.polygon);
}

static void writeBody(std::FILE *f, const Body &b) {
    writeRaw(f, b.score);
    auto n = static_cast<uint32_t>(b.bodyShape.size());
    writeRaw(f, n);
    for (const auto &pt : b.bodyShape) {
        writeRaw(f, static_cast<int32_t>(pt.x));
        writeRaw(f, static_cast<int32_t>(pt.y));
    }
}

static void writeEye(std::FILE *f, const Eye &e) {
    writeString(f, e.label);
    writeRaw(f, e.score);
    auto n = static_cast<uint32_t>(e.eyeShape.size());
    writeRaw(f, n);
    for (const auto &pt : e.eyeShape) {
        writeRaw(f, static_cast<int32_t>(pt.x));
        writeRaw(f, static_cast<int32_t>(pt.y));
    }
}

// ── Low-level read helpers ────────────────────────────────────────────────────

template<typename T>
static bool readRaw(std::FILE *f, T &out) {
    return std::fread(&out, sizeof(T), 1, f) == 1;
}

static bool readString(std::FILE *f, std::string &out) {
    uint32_t len = 0;
    if (!readRaw(f, len)) return false;
    out.resize(len);
    if (len && std::fread(out.data(), 1, len, f) != len) return false;
    return true;
}

static bool readPolygon(std::FILE *f, std::vector<cv::Point> &poly) {
    uint32_t n = 0;
    if (!readRaw(f, n)) return false;
    poly.resize(n);
    for (auto &pt : poly) {
        int32_t x = 0, y = 0;
        if (!readRaw(f, x) || !readRaw(f, y)) return false;
        pt = cv::Point(x, y);
    }
    return true;
}

static bool readDetection(std::FILE *f, Detection &d) {
    if (!readString(f, d.label))                             return false;
    if (!readRaw(f, d.score))                                return false;
    if (std::fread(d.box.data(), sizeof(float), 4, f) != 4) return false;
    return readPolygon(f, d.polygon);
}

static bool readBody(std::FILE *f, Body &b) {
    if (!readRaw(f, b.score)) return false;
    uint32_t n = 0;
    if (!readRaw(f, n)) return false;
    b.bodyShape.resize(n);
    for (auto &pt : b.bodyShape) {
        int32_t x = 0, y = 0;
        if (!readRaw(f, x) || !readRaw(f, y)) return false;
        pt = cv::Point(x, y);
    }
    return true;
}

static bool readEye(std::FILE *f, Eye &e) {
    if (!readString(f, e.label)) return false;
    if (!readRaw(f, e.score)) return false;
    uint32_t n = 0;
    if (!readRaw(f, n)) return false;
    e.eyeShape.resize(n);
    for (auto &pt : e.eyeShape) {
        int32_t x = 0, y = 0;
        if (!readRaw(f, x) || !readRaw(f, y)) return false;
        pt = cv::Point(x, y);
    }
    return true;
}

// ── Shared ImageDetectionOutput serialization ─────────────────────────────────
//
// Format per optional field:
//   bool present
//   if present: uint32_t count, then count * <item>
//
// nullopt and present-but-empty ({}) are distinct states.
//
// Confidence gating (applied on read, not stored per-field):
//   cached nudenet_min_confidence > current  →  discard features + eyes (nullopt)
//   cached hd_min_confidence      > current  →  discard bodies (nullopt)

template<typename T>
static void writeOptionalVec(std::FILE *f,
                             const std::optional<std::vector<T>> &opt,
                             void (*writeItem)(std::FILE *, const T &))
{
    const bool present = opt.has_value();
    writeRaw(f, present);
    if (!present) return;

    writeRaw(f, static_cast<uint32_t>(opt->size()));
    for (const auto &item : *opt)
        writeItem(f, item);
}

template<typename T>
static bool readOptionalVec(std::FILE *f,
                            std::optional<std::vector<T>> &opt,
                            bool (*readItem)(std::FILE *, T &),
                            bool discard = false)
{
    bool present = false;
    if (!readRaw(f, present)) return false;
    if (!present) { opt = std::nullopt; return true; }

    uint32_t n = 0;
    if (!readRaw(f, n)) return false;

    if (discard) {
        // The data must still be consumed from the stream even if we don't keep it.
        std::optional<std::vector<T>> throwaway;
        throwaway.emplace(n);
        for (auto &item : *throwaway)
            if (!readItem(f, item)) return false;
        opt = std::nullopt;
    } else {
        opt.emplace(n);
        for (auto &item : *opt)
            if (!readItem(f, item)) return false;
    }

    return true;
}

struct ConfidenceThresholds {
    float nudenet_min_confidence;
    float hd_min_confidence;
};

static void writeConfidenceThresholds(std::FILE *f, const CoreConfig &flags) {
    writeRaw(f, flags.nudenet_min_confidence);
    writeRaw(f, flags.hd_min_confidence);
}

// Returns the thresholds read from the file, used by the caller to gate fields.
static bool readConfidenceThresholds(std::FILE *f, ConfidenceThresholds &out) {
    if (!readRaw(f, out.nudenet_min_confidence)) return false;
    if (!readRaw(f, out.hd_min_confidence))      return false;
    return true;
}

static bool readImageDetectionOutput(std::FILE *f, ImageDetectionOutput &pr,
                                     const ConfidenceThresholds &cached, const CoreConfig &current) {
    const bool discardNudenet = cached.nudenet_min_confidence > current.nudenet_min_confidence;
    const bool discardHd      = cached.hd_min_confidence      > current.hd_min_confidence;

    if (!readOptionalVec(f, pr.features, readDetection, discardNudenet)) return false;
    if (!readOptionalVec(f, pr.bodies,   readBody,      discardHd))      return false;
    if (!readOptionalVec(f, pr.eyes,     readEye,       discardNudenet)) return false;
    return true;
}

static void writeImageDetectionOutput(std::FILE *f, const ImageDetectionOutput &pr) {
    writeOptionalVec(f, pr.features, writeDetection);
    writeOptionalVec(f, pr.bodies,   writeBody);
    writeOptionalVec(f, pr.eyes,     writeEye);
}

// ── Image cache ───────────────────────────────────────────────────────────────

ImageDetectionOutput readImageCache(const std::optional<std::string> &path, const CoreConfig &config) {
    if (!path.has_value()) return {};

    FileGuard fg(path->c_str(), "rb");
    if (!fg) return {};

    uint32_t magic = 0, version = 0;
    if (!readRaw(fg.f, magic)   || magic   != IMG_CACHE_MAGIC)   return {};
    if (!readRaw(fg.f, version) || version != IMG_CACHE_VERSION) return {};

    ConfidenceThresholds cached{};
    if (!readConfidenceThresholds(fg.f, cached)) return {};

    ImageDetectionOutput output;
    if (!readImageDetectionOutput(fg.f, output, cached, config)) return {};
    return output;
}

void writeImageCache(const std::optional<std::string> &path, const ImageDetectionOutput &data, const CoreConfig &config) {
    if (!path.has_value()) return;
    std::filesystem::create_directories(std::filesystem::path(*path).parent_path());

    FileGuard fg(path->c_str(), "wb");
    if (!fg) throw std::runtime_error("Failed to open file for writing: " + *path);

    writeRaw(fg.f, IMG_CACHE_MAGIC);
    writeRaw(fg.f, IMG_CACHE_VERSION);
    writeConfidenceThresholds(fg.f, config);
    writeImageDetectionOutput(fg.f, data);
}

// ── Video cache ───────────────────────────────────────────────────────────────

VideoDetectionOutput readVideoCache(const std::filesystem::path &path, const CoreConfig &config) {
    if (!std::filesystem::exists(path)) return {};

    FileGuard fg(path.string().c_str(), "rb");
    if (!fg) return {};

    uint32_t magic = 0, version = 0, n_frames = 0;
    if (!readRaw(fg.f, magic)   || magic   != VID_CACHE_MAGIC)   return {};
    if (!readRaw(fg.f, version) || version != VID_CACHE_VERSION) return {};

    ConfidenceThresholds cached{};
    if (!readConfidenceThresholds(fg.f, cached)) return {};

    if (!readRaw(fg.f, n_frames)) return {};

    VideoDetectionOutput result;
    for (uint32_t i = 0; i < n_frames; ++i) {
        uint32_t frame_num = 0;
        if (!readRaw(fg.f, frame_num)) return {};

        ImageDetectionOutput pr;
        if (!readImageDetectionOutput(fg.f, pr, cached, config)) return {};
        result[frame_num] = std::move(pr);
    }

    return result;
}

void writeVideoCache(const std::filesystem::path &path, const VideoDetectionOutput &data, const CoreConfig &config) {
    std::filesystem::create_directories(path.parent_path());

    FileGuard fg(path.string().c_str(), "wb");
    if (!fg) throw std::runtime_error("writeVideoCache: cannot open " + path.string());

    writeRaw(fg.f, VID_CACHE_MAGIC);
    writeRaw(fg.f, VID_CACHE_VERSION);
    writeConfidenceThresholds(fg.f, config);
    writeRaw(fg.f, static_cast<uint32_t>(data.size()));

    for (const auto &[frame_num, pr] : data) {
        writeRaw(fg.f, static_cast<uint32_t>(frame_num));
        writeImageDetectionOutput(fg.f, pr);
    }
}