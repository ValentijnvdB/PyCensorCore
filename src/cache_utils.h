#ifndef CENSORCORE_CACHE_UTILS_H
#define CENSORCORE_CACHE_UTILS_H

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

/** Reads an image cache file; empty if missing, unreadable or from another version. */
CacheEntries readImageCache(const std::optional<std::filesystem::path>& path);

/** Writes an image cache file, creating its folder. */
void writeImageCache(const std::filesystem::path& path, const CacheEntries& entries);

/** Reads a video cache file; empty if missing, unreadable or from another version. */
VideoCache readVideoCache(const std::filesystem::path& path);

/** Writes a video cache file, creating its folder. */
void writeVideoCache(const std::filesystem::path& path, const VideoCache& cache);

#endif //CENSORCORE_CACHE_UTILS_H
