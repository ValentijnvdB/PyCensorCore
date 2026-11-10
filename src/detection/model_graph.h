#ifndef CENSORCORE_MODEL_GRAPH_H
#define CENSORCORE_MODEL_GRAPH_H

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <optional>
#include <string>
#include <vector>

#include "detection_types.h"
#include "../config/censor_config.h"
#include "../config/pipeline_config.h"

struct Job;

/**
 * All detection stages of a pipeline: the YOLO models (whole-image or
 * cascaded on crops of other labels) and the optional landmark stage.
 *
 * Stages run on demand: plan() works out which stages a censor config needs,
 * run() executes the ones whose results are not known yet.
 */
class ModelGraph {
public:
    /**
     * @param parallel  submit independent stages together and run clip_to-only
     *                  stages up front ('p'), or run stages one at a time and
     *                  clip_to-only stages only when a detection needs them ('s').
     */
    ModelGraph(const PipelineConfig& config, bool parallel);
    ~ModelGraph();

    void start();
    void stop();

    struct Plan {
        std::vector<std::string> stages;  // run when missing, in dependency order
        std::vector<std::string> lazy;    // clip_to-only stages, run when a detection needs clipping
    };

    /** The stages a censor config needs; every stage when config is null. */
    [[nodiscard]] Plan plan(const CensorConfig* config) const;

    /** The planned stages that `dets` lacks (lazy ones only when a detection needs them). */
    [[nodiscard]] std::vector<std::string> missing(const Plan& plan, const StageDetections& dets,
                                                   const CensorConfig* config) const;

    /**
     * Runs the planned stages missing from `dets` and adds their results.
     * Stops early (without error) when the job is cancelled. Throws on failure.
     * @return the stages that ran
     */
    std::vector<std::string> run(const Job& job, StageDetections& dets, const Plan& plan,
                                 const CensorConfig* config) const;

    /**
     * Checks a censor config against the pipeline: errors (thrown) for clip_to
     * targets and shape MASK that cannot work, a warning (once per label) for
     * labels no model produces.
     */
    void validate(const CensorConfig& config) const;

    /** Stage names in config order, landmarks last. */
    [[nodiscard]] const std::vector<std::string>& stageNames() const { return _order; }

    /** Whether a stage outputs polygons (segmentation / landmarks); nullopt for an unknown stage name. */
    [[nodiscard]] std::optional<bool> stagePolygons(const std::string& name) const;

    /** Every label the pipeline can produce -> the stage that produces it. */
    [[nodiscard]] const std::map<std::string, std::string>& labels() const { return _labelOwner; }

    /** Cache fingerprint of every stage for a job input size (covers model file, options and parents). */
    [[nodiscard]] std::map<std::string, std::string> fingerprints(int size) const;

private:
    struct Stage;
    struct Pending;

    [[nodiscard]] const Stage& stage(const std::string& name) const;
    [[nodiscard]] bool lazyNeeded(const Stage& s, const StageDetections& dets, const CensorConfig* config) const;
    [[nodiscard]] Pending submit(const Stage& s, const Job& job, const StageDetections& dets) const;
    [[nodiscard]] std::vector<Detection> collect(const Stage& s, Pending& pending) const;
    [[nodiscard]] std::string fingerprint(const Stage& s, int size) const;

    std::vector<std::unique_ptr<Stage>>  _stages;     // config order, landmarks last
    std::vector<std::string>             _order;      // their names
    std::vector<std::string>             _topo;       // dependency order
    std::map<std::string, std::string>   _labelOwner;
    bool                                 _parallel;

    mutable std::mutex                   _warnMutex;
    mutable std::set<std::string>        _warned;
};

#endif // CENSORCORE_MODEL_GRAPH_H
