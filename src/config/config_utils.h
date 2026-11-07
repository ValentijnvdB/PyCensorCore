#ifndef CENSORCORE_CONFIG_UTILS_H
#define CENSORCORE_CONFIG_UTILS_H

#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

/** Reads a .yml, .yaml or .json file into JSON without interpreting it. */
nlohmann::json readConfigFile(const std::string& path);

/** Prints a warning to stderr. */
void logConfigWarning(const std::string& msg);

/** The candidate closest to `key` (substring or edit distance <= 2), or "" if none is close. */
std::string closestMatch(const std::string& key, const std::vector<std::string>& candidates);

/** " (did you mean 'x'?)" for the closest candidate, or "". */
std::string didYouMean(const std::string& key, const std::vector<std::string>& candidates);

/**
 * Warns about keys of `j` not in `known`, suggesting the closest known key.
 * `hints` gives a fixed message for keys that were removed or renamed.
 */
void warnUnknownKeys(const nlohmann::json& j, const std::vector<std::string>& known, const std::string& where,
                     const std::map<std::string, std::string>& hints = {});

#endif // CENSORCORE_CONFIG_UTILS_H
