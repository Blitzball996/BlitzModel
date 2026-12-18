#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace blitz {

struct Observation {
    std::string source;
    std::string payload;
    std::uint64_t state_id = 0;
};

using History = std::vector<Observation>;

struct Request {
    std::string task_id;
    std::string objective;
    std::string capability;
    double max_uncertainty = 0.25;
};

struct Candidate {
    std::string action;
    double uncertainty = 1.0;
};

struct Proposal {
    std::string session_id;
    std::uint64_t proposal_id;
    std::uint64_t state_id;
    Request request;
    std::string model_id;
    Candidate candidate;
};

// Only the host's independent receipt store supplies evidence.
struct Evidence {
    std::string session_id;
    std::string task_id;
    std::uint64_t proposal_id = 0;
    std::uint64_t state_id = 0;
    std::string action;
    std::string receipt_id;
    std::string source;
    std::string measurement;
    bool succeeded = false;
};

struct Verification {
    bool accepted;
    std::string reason;
};

using Model = std::function<std::optional<Candidate>(const Request&, const History&)>;
using ReadReceipt = std::function<std::optional<Evidence>(const std::string&)>;
using CheckResult = std::function<bool(const Proposal&, const Evidence&, const History&)>;

class ModelRegistry {
public:
    void register_model(std::string id, std::set<std::string> capabilities, Model model);

private:
    friend class Runtime;
    struct Entry {
        std::set<std::string> capabilities;
        Model invoke;
    };
    std::map<std::string, Entry> models_;
};

// Single-threaded. Callbacks run synchronously and cannot mutate this runtime.
class Runtime {
public:
    Runtime(std::string session_id, ModelRegistry models, ReadReceipt read, CheckResult check,
            std::size_t history_limit = 64);
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    bool observe(const std::string& task_id, Observation observation);
    const History& history(const std::string& task_id) const;
    std::optional<Proposal> propose(const Request& request);
    Verification verify(const std::string& task_id, std::uint64_t proposal_id,
                        const std::string& receipt_id);

private:
    struct Task {
        History history;
        std::optional<Proposal> pending;
    };
    std::string session_id_;
    ModelRegistry registry_;
    ReadReceipt read_;
    CheckResult check_;
    std::size_t history_limit_;
    std::unordered_map<std::string, Task> tasks_;
    std::unordered_set<std::string> consumed_;
    std::uint64_t next_id_ = 1;
    bool busy_ = false;
};

}  // namespace blitz
