#include "cache_utils.h"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

// Format (little-endian, native sizes):
//   uint32 magic, uint32 version
//   image: <entries>
//   video: uint32 frame count, then per frame: uint32 frame number, <entries>
//   <entries>: uint32 count, then per entry: string stage, string fingerprint,
//              uint32 count, then per detection:
//                string label, float score, float[4] box,
//                uint32 part count, then per part: polygon,
//                string parent_stage, int32 parent
//   polygon: uint32 count, then count * (int32 x, int32 y)
//   string:  uint32 length, then bytes

constexpr uint32_t IMG_CACHE_MAGIC   = 0x56494D47u;
constexpr uint32_t VID_CACHE_MAGIC   = 0x56434348u;
constexpr uint32_t CACHE_VERSION     = 6u;  // 5: per-stage entries with fingerprints; 6: multi-part outlines

constexpr uint32_t MAX_COUNT = 1u << 24;  // guards against corrupt files

// ------------------------------------ file guard ------------------------------------

namespace {

struct FileGuard {
    std::FILE* f = nullptr;
    FileGuard(const char* path, const char* mode) : f(std::fopen(path, mode)) {}
    ~FileGuard() { if (f) std::fclose(f); }
    explicit operator bool() const { return f != nullptr; }
    FileGuard(const FileGuard&)            = delete;
    FileGuard& operator=(const FileGuard&) = delete;
};

/**
 * Writes `path` atomically: `body(FILE*)` writes a temporary file next to it, which then replaces `path`.
 * Throws std::runtime_error if the file can't be written.
 */
template <typename Body>
void writeAtomically(const std::filesystem::path& path, Body&& body) {
    std::filesystem::create_directories(path.parent_path());
    static std::atomic<uint64_t> counter{0};
    static const uint64_t salt = std::random_device{}();
    const auto tmp = path.parent_path() /
        (".tmp_" + path.filename().string() + "." + hexHash(salt ^ (counter.fetch_add(1) * 0x9E3779B97F4A7C15ULL)));

    bool ok = false;
    {
        const FileGuard fg(tmp.string().c_str(), "wb");
        if (!fg) throw std::runtime_error("cannot write cache file " + path.string());
        body(fg.f);
        ok = std::fflush(fg.f) == 0 && !std::ferror(fg.f);
    }
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("cannot write cache file " + path.string());
    }
}

// ------------------------------------ write ------------------------------------

template <typename T>
void writeRaw(std::FILE* f, const T& v) {
    std::fwrite(&v, sizeof(T), 1, f);
}

void writeString(std::FILE* f, const std::string& s) {
    writeRaw(f, static_cast<uint32_t>(s.size()));
    if (!s.empty()) std::fwrite(s.data(), 1, s.size(), f);
}

void writeDetection(std::FILE* f, const Detection& d) {
    writeString(f, d.label);
    writeRaw(f, d.score);
    std::fwrite(d.box.data(), sizeof(float), 4, f);
    writeRaw(f, static_cast<uint32_t>(d.polygons.size()));
    for (const auto& part : d.polygons) {
        writeRaw(f, static_cast<uint32_t>(part.size()));
        for (const auto& pt : part) {
            writeRaw(f, static_cast<int32_t>(pt.x));
            writeRaw(f, static_cast<int32_t>(pt.y));
        }
    }
    writeString(f, d.parent_stage);
    writeRaw(f, static_cast<int32_t>(d.parent));
}

void writeEntries(std::FILE* f, const CacheEntries& entries) {
    writeRaw(f, static_cast<uint32_t>(entries.size()));
    for (const auto& [stage, entry] : entries) {
        writeString(f, stage);
        writeString(f, entry.fingerprint);
        writeRaw(f, static_cast<uint32_t>(entry.detections.size()));
        for (const auto& d : entry.detections) writeDetection(f, d);
    }
}

// ------------------------------------ read ------------------------------------

template <typename T>
bool readRaw(std::FILE* f, T& out) {
    return std::fread(&out, sizeof(T), 1, f) == 1;
}

bool readCount(std::FILE* f, uint32_t& n) {
    return readRaw(f, n) && n <= MAX_COUNT;
}

bool readString(std::FILE* f, std::string& out) {
    uint32_t len = 0;
    if (!readCount(f, len)) return false;
    out.resize(len);
    return len == 0 || std::fread(out.data(), 1, len, f) == len;
}

bool readDetection(std::FILE* f, Detection& d) {
    if (!readString(f, d.label) || !readRaw(f, d.score)) return false;
    if (std::fread(d.box.data(), sizeof(float), 4, f) != 4) return false;
    uint32_t parts = 0;
    if (!readCount(f, parts)) return false;
    d.polygons.resize(parts);
    for (auto& part : d.polygons) {
        uint32_t n = 0;
        if (!readCount(f, n)) return false;
        part.resize(n);
        for (auto& pt : part) {
            int32_t x = 0, y = 0;
            if (!readRaw(f, x) || !readRaw(f, y)) return false;
            pt = {x, y};
        }
    }
    int32_t parent = -1;
    if (!readString(f, d.parent_stage) || !readRaw(f, parent)) return false;
    d.parent = parent;
    return true;
}

bool readEntries(std::FILE* f, CacheEntries& entries) {
    uint32_t n = 0;
    if (!readCount(f, n)) return false;
    for (uint32_t i = 0; i < n; ++i) {
        std::string stage;
        CachedStage entry;
        uint32_t count = 0;
        if (!readString(f, stage) || !readString(f, entry.fingerprint) || !readCount(f, count)) return false;
        entry.detections.resize(count);
        for (auto& d : entry.detections)
            if (!readDetection(f, d)) return false;
        entries[stage] = std::move(entry);
    }
    return true;
}

bool readHeader(std::FILE* f, const uint32_t expectedMagic) {
    uint32_t magic = 0, version = 0;
    return readRaw(f, magic) && magic == expectedMagic && readRaw(f, version) && version == CACHE_VERSION;
}

} // namespace

// ------------------------------------ entries <-> detections ------------------------------------

StageDetections cachedDetections(const CacheEntries& entries, const std::map<std::string, std::string>& fingerprints) {
    StageDetections out;
    for (const auto& [stage, fp] : fingerprints) {
        const auto it = entries.find(stage);
        if (it != entries.end() && it->second.fingerprint == fp) out[stage] = it->second.detections;
    }
    return out;
}

void updateCache(CacheEntries& entries, const StageDetections& detections,
                 const std::map<std::string, std::string>& fingerprints) {
    for (const auto& [stage, dets] : detections) {
        const auto fp = fingerprints.find(stage);
        if (fp != fingerprints.end()) entries[stage] = CachedStage{fp->second, dets};
    }
}

// ------------------------------------ image cache ------------------------------------

CacheEntries readImageCache(const std::optional<std::filesystem::path>& path) {
    if (!path || !std::filesystem::exists(*path)) return {};
    const FileGuard fg(path->string().c_str(), "rb");
    CacheEntries entries;
    if (!fg || !readHeader(fg.f, IMG_CACHE_MAGIC) || !readEntries(fg.f, entries)) return {};
    return entries;
}

void writeImageCache(const std::filesystem::path& path, const CacheEntries& entries) {
    writeAtomically(path, [&](std::FILE* f) {
        writeRaw(f, IMG_CACHE_MAGIC);
        writeRaw(f, CACHE_VERSION);
        writeEntries(f, entries);
    });
}

// ------------------------------------ video cache ------------------------------------

VideoCache readVideoCache(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) return {};
    const FileGuard fg(path.string().c_str(), "rb");
    uint32_t frames = 0;
    if (!fg || !readHeader(fg.f, VID_CACHE_MAGIC) || !readCount(fg.f, frames)) return {};

    VideoCache cache;
    for (uint32_t i = 0; i < frames; ++i) {
        uint32_t frame = 0;
        if (!readRaw(fg.f, frame) || !readEntries(fg.f, cache[frame])) return {};
    }
    return cache;
}

void writeVideoCache(const std::filesystem::path& path, const VideoCache& cache) {
    writeAtomically(path, [&](std::FILE* f) {
        writeRaw(f, VID_CACHE_MAGIC);
        writeRaw(f, CACHE_VERSION);
        writeRaw(f, static_cast<uint32_t>(cache.size()));
        for (const auto& [frame, entries] : cache) {
            writeRaw(f, static_cast<uint32_t>(frame));
            writeEntries(f, entries);
        }
    });
}

// ------------------------------------ cache keys ------------------------------------

uint64_t fnv1a64(const void* data, const size_t size, uint64_t hash) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string hexHash(const uint64_t hash) {
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << hash;
    return oss.str();
}

std::string hashFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::vector<char> buffer(1 << 20);
    uint64_t hash = FNV_OFFSET_BASIS;
    while (in.read(buffer.data(), static_cast<std::streamsize>(buffer.size())) || in.gcount() > 0) {
        hash = fnv1a64(buffer.data(), static_cast<size_t>(in.gcount()), hash);
    }
    if (in.bad()) throw std::runtime_error("cannot read " + path.string());
    return hexHash(hash);
}
