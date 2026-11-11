#ifndef CENSORCORE_CACHE_UTILS_H
#define CENSORCORE_CACHE_UTILS_H

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "detection/detection_types.h"

/** The cached result of one stage, valid while the stage's fingerprint matches. */
struct CachedStage {
    std::string            fingerprint;
    std::vector<Detection> detections;
};

/** Cached stages of one image (or video frame), by stage name. */
using CacheEntries = std::map<std::string, CachedStage>;

/** Cached stages of every analysed frame of a video, by frame number. */
using VideoCache = std::map<unsigned int, CacheEntries>;

/** The entries whose fingerprint matches the current pipeline. */
StageDetections cachedDetections(const CacheEntries& entries, const std::map<std::string, std::string>& fingerprints);

/** Stores the current pipeline's detections in `entries` (other entries are kept). */
void updateCache(CacheEntries& entries, const StageDetections& detections,
                 const std::map<std::string, std::string>& fingerprints);

// ------------------------------------ cache keys ------------------------------------

constexpr uint64_t FNV_OFFSET_BASIS = 14695981039346656037ULL;

/** 64-bit FNV-1a of `size` bytes, continuing from `hash` (to hash data in pieces). */
uint64_t fnv1a64(const void* data, size_t size, uint64_t hash = FNV_OFFSET_BASIS);

/** A hash as 16 hex characters: the name of a cache file. */
std::string hexHash(uint64_t hash);

/**
 * Hash of a file's contents (16 hex characters). Videos are cached under it, so the same video under another
 * name or in another folder finds its cache. Throws std::runtime_error if the file can't be read.
 */
std::string hashFile(const std::filesystem::path& path);

// ------------------------------------ cache files ------------------------------------
// Writes are atomic (a temporary file, then a rename), so a reader never sees a half-written file.

/** Reads an image cache file; empty if missing, unreadable or from another version. */
CacheEntries readImageCache(const std::optional<std::filesystem::path>& path);

/** Writes an image cache file, creating its folder. */
void writeImageCache(const std::filesystem::path& path, const CacheEntries& entries);

/** Reads a video cache file; empty if missing, unreadable or from another version. */
VideoCache readVideoCache(const std::filesystem::path& path);

/** Writes a video cache file, creating its folder. */
void writeVideoCache(const std::filesystem::path& path, const VideoCache& cache);

#endif //CENSORCORE_CACHE_UTILS_H
