#include "config_utils.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

using json = nlohmann::json;

void logConfigWarning(const std::string& msg) {
    std::cerr << "[censor_core] WARNING: " << msg << "\n";
}

// ------------------------------------ YAML -> JSON ------------------------------------

static json yamlToJson(const YAML::Node& node) {
    switch (node.Type()) {
        case YAML::NodeType::Map: {
            json obj = json::object();
            for (const auto& kv : node)
                obj[kv.first.as<std::string>()] = yamlToJson(kv.second);
            return obj;
        }
        case YAML::NodeType::Sequence: {
            json arr = json::array();
            for (const auto& item : node)
                arr.push_back(yamlToJson(item));
            return arr;
        }
        case YAML::NodeType::Scalar: {
            // Try to preserve types
            try { return node.as<bool>(); }   catch (...) {}
            try { return node.as<int>(); }    catch (...) {}
            try { return node.as<double>(); } catch (...) {}
            return node.as<std::string>();
        }
        case YAML::NodeType::Null:
        default:
            return nullptr;
    }
}

json readConfigFile(const std::string& path) {
    if (std::filesystem::path(path).extension() == ".json") {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error("Failed to open JSON file: " + path);
        return json::parse(f);
    }

    // Treat everything else as YAML
    try {
        return yamlToJson(YAML::LoadFile(path));
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Failed to load YAML file '" + path + "': " + e.what());
    }
}

// ------------------------------------ Suggestions ------------------------------------

static size_t editDistance(const std::string& a, const std::string& b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1] ? 1 : 0)});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

std::string closestMatch(const std::string& key, const std::vector<std::string>& candidates) {
    std::string best;
    size_t bestDistance = 3;  // only suggest close matches
    for (const auto& c : candidates) {
        const bool related = !key.empty() && (c.find(key) != std::string::npos || key.find(c) != std::string::npos);
        const size_t d = related ? 0 : editDistance(key, c);
        if (d < bestDistance) {
            bestDistance = d;
            best = c;
        }
    }
    return best;
}

std::string didYouMean(const std::string& key, const std::vector<std::string>& candidates) {
    const auto match = closestMatch(key, candidates);
    return match.empty() ? "" : " (did you mean '" + match + "'?)";
}

void warnUnknownKeys(const json& j, const std::vector<std::string>& known, const std::string& where,
                     const std::map<std::string, std::string>& hints) {
    if (!j.is_object()) return;
    for (const auto& [key, _] : j.items()) {
        if (std::find(known.begin(), known.end(), key) != known.end()) continue;
        if (const auto hint = hints.find(key); hint != hints.end()) {
            logConfigWarning("Key '" + key + "' in " + where + " is no longer supported: " + hint->second);
            continue;
        }
        const auto suggestion = didYouMean(key, known);
        logConfigWarning("Unknown key '" + key + "' in " + where + " is ignored" +
                         (suggestion.empty() ? "." : suggestion + "."));
    }
}
