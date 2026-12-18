#include "blitz/runtime.hpp"

namespace blitz {

void ModelRegistry::register_model(std::string id, std::string capabilities) {
    models_[std::move(id)] = std::move(capabilities);
}

bool ModelRegistry::contains(const std::string& id) const {
    return models_.find(id) != models_.end();
}

std::string ModelRegistry::capabilities(const std::string& id) const {
    const auto it = models_.find(id);
    return it == models_.end() ? std::string{} : it->second;
}

void Runtime::observe(const Observation& observation) {
    history_.push_back(observation);
}

Proposal Runtime::propose(const std::string& task_id, const std::string& objective) {
    Proposal proposal;
    proposal.task_id = task_id;
    proposal.model_id = "blitz-controller";
    proposal.action = objective;
    proposal.uncertainty = history_.empty() ? 1.0 : 0.5;
    return proposal;
}

Verification Runtime::verify(const Proposal& proposal, const std::string& evidence) const {
    Verification result;
    result.accepted = !proposal.action.empty() && !evidence.empty();
    result.evidence = evidence;
    result.reason = result.accepted ? "evidence_present" : "missing_action_or_evidence";
    return result;
}

}  // namespace blitz
