#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace blitz {

struct Observation {
    std::string source;
    std::string payload;
    std::uint64_t state_id = 0;
};

struct Proposal {
    std::string task_id;
    std::string model_id;
    std::string action;
    double uncertainty = 1.0;
};

struct Verification {
    bool accepted = false;
    std::string evidence;
    std::string reason;
};

class ModelRegistry {
public:
    void register_model(std::string id, std::string capabilities);
    bool contains(const std::string& id) const;
    std::string capabilities(const std::string& id) const;
private:
    std::unordered_map<std::string, std::string> models_;
};

class Runtime {
public:
    void observe(const Observation& observation);
    Proposal propose(const std::string& task_id, const std::string& objective);
    Verification verify(const Proposal& proposal, const std::string& evidence) const;
    const std::vector<Observation>& history() const { return history_; }
    ModelRegistry& registry() { return registry_; }
private:
    ModelRegistry registry_;
    std::vector<Observation> history_;
};

}  // namespace blitz
