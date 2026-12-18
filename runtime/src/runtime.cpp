#include "blitz/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace blitz {
namespace {

bool has_text(const std::string& value) {
    return value.find_first_not_of(" \t\n\r\f\v") != std::string::npos;
}

bool probability(double value) {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

struct CallbackScope {
    bool& busy;
    explicit CallbackScope(bool& flag) : busy(flag) { busy = true; }
    ~CallbackScope() { busy = false; }
};

}  // namespace

void ModelRegistry::register_model(std::string id, std::set<std::string> capabilities, Model model) {
    if (!has_text(id) || !model || capabilities.empty() ||
        !std::all_of(capabilities.begin(), capabilities.end(), has_text)) {
        throw std::invalid_argument("model id, capabilities and callback required");
    }
    if (!models_.emplace(std::move(id), Entry{std::move(capabilities), std::move(model)}).second) {
        throw std::invalid_argument("duplicate model id");
    }
}

Runtime::Runtime(std::string session_id, ModelRegistry models, ReadReceipt read, CheckResult check,
                 std::size_t history_limit)
    : session_id_(std::move(session_id)), registry_(std::move(models)), read_(std::move(read)),
      check_(std::move(check)), history_limit_(history_limit) {
    if (!has_text(session_id_) || !read_ || !check_ || !history_limit_) {
        throw std::invalid_argument("session, receipt reader, result checker and history required");
    }
}

bool Runtime::observe(const std::string& task_id, Observation observation) {
    if (busy_ || !has_text(task_id) || !observation.state_id ||
        !has_text(observation.source) || !has_text(observation.payload)) {
        return false;
    }
    auto& task = tasks_[task_id];
    auto& history = task.history;
    if (!history.empty() && observation.state_id <= history.back().state_id) {
        return false;
    }
    task.pending.reset();
    history.push_back(std::move(observation));
    if (history.size() > history_limit_) {
        history.erase(history.begin());
    }
    return true;
}

const History& Runtime::history(const std::string& task_id) const {
    static const History empty;
    const auto it = tasks_.find(task_id);
    return it == tasks_.end() ? empty : it->second.history;
}

std::optional<Proposal> Runtime::propose(const Request& request) {
    const auto it = tasks_.find(request.task_id);
    if (busy_ || it == tasks_.end()) {
        return std::nullopt;
    }
    auto& task = it->second;
    task.pending.reset();
    if (task.history.empty() || !has_text(request.objective) || !has_text(request.capability) ||
        !probability(request.max_uncertainty) || next_id_ == 0) {
        return std::nullopt;
    }
    CallbackScope scope(busy_);
    // Map order breaks ties. A failed model cannot nominate a fallback.
    std::optional<Proposal> best;
    for (const auto& [id, entry] : registry_.models_) {
        if (!entry.capabilities.count(request.capability)) {
            continue;
        }
        std::optional<Candidate> result;
        try {
            result = entry.invoke(request, task.history);
        } catch (...) {
            continue;
        }
        if (!result || !has_text(result->action) || !probability(result->uncertainty) ||
            result->uncertainty > request.max_uncertainty ||
            (best && result->uncertainty >= best->candidate.uncertainty)) {
            continue;
        }
        best = Proposal{session_id_, next_id_, task.history.back().state_id, request, id, *result};
    }
    if (best) {
        task.pending = best;
        ++next_id_;
    }
    return best;
}

Verification Runtime::verify(const std::string& task_id, std::uint64_t proposal_id,
                             const std::string& receipt_id) {
    const auto it = tasks_.find(task_id);
    if (busy_ || it == tasks_.end() || !it->second.pending ||
        it->second.pending->proposal_id != proposal_id) {
        return {false, "no_matching_proposal"};
    }
    CallbackScope scope(busy_);
    // Consume the original proposal before entering either host callback.
    auto& task = it->second;
    const auto proposal = std::move(*task.pending);
    task.pending.reset();
    if (!has_text(receipt_id) || consumed_.count(receipt_id)) {
        return {false, "invalid_or_used_receipt"};
    }
    try {
        const auto evidence = read_(receipt_id);
        if (!evidence || evidence->receipt_id != receipt_id || evidence->session_id != session_id_ ||
            evidence->task_id != task_id || evidence->proposal_id != proposal_id ||
            evidence->state_id != proposal.state_id || evidence->action != proposal.candidate.action) {
            return {false, "missing_or_mismatched_evidence"};
        }
        consumed_.insert(receipt_id);
        if (!evidence->succeeded || !has_text(evidence->measurement) || !has_text(evidence->source) ||
            evidence->source == proposal.model_id) {
            return {false, "invalid_result"};
        }
        if (!check_(proposal, *evidence, task.history)) {
            return {false, "postcondition_failed"};
        }
        return {true, "verified"};
    } catch (...) {
        return {false, "verifier_error"};
    }
}

}  // namespace blitz
