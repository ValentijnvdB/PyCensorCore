#ifndef CENSORCORE_CACHE_UTILS_H
#define CENSORCORE_CACHE_UTILS_H
#include "detection/runner/detection.h"
#include "video/video_pipeline.h"

/**
 * Checks path, if exists, reads and returns the content.
 * otherwise, return ProcessedOutput where all optionals are not set.
 * @param path the path to the cache file.
 * @return the content of the cache or empty file.
 */
ImageDetectionOutput readImageCache(const std::optional<std::string>& path);

/**
 * Write content to path as binary
 * @param path the path to write to
 * @param data the data to write
 */
void writeImageCache(const std::optional<std::string>& path, const ImageDetectionOutput& data);

/**
 * Reads the cache at path and returns the content.
 * If not exists, returns an empty VideoDetectionOutput.
 * @param path the cache file
 * @return the content of path, or empty VideoDetectionOutput.
 */
VideoDetectionOutput readVideoCache(const std::filesystem::path &path);

/**
 * Write data to path as binary
 * @param path the cache file to write to
 * @param data the data to write
 */
void writeVideoCache(const std::filesystem::path &path, const VideoDetectionOutput &data);

#endif //CENSORCORE_CACHE_UTILS_H
