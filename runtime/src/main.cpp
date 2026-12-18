#include "blitz/runtime.hpp"

#include <iostream>
#include <utility>

int main() {
    blitz::ModelRegistry models;
    models.register_model("reader", {"read_state"}, [](const auto&, const auto&) {
        return blitz::Candidate{"read_count", 0.1};
    });
    std::optional<blitz::Evidence> record;
    blitz::Runtime runtime("local-example", std::move(models),
        [&](const std::string&) { return record; },
        [](const auto& proposal, const auto& evidence, const auto& history) {
            return proposal.request.objective == "confirm_count" &&
                   evidence.source == "counter" && evidence.measurement == history.back().payload;
        });

    runtime.observe("inventory", {"snapshot", "3", 1});
    const auto proposal = runtime.propose({"inventory", "confirm_count", "read_state"});
    if (!proposal || proposal->candidate.action != "read_count") {
        return 1;
    }
    // Example host-side read. The model has no access to the receipt store.
    record = blitz::Evidence{proposal->session_id, "inventory", proposal->proposal_id,
                             proposal->state_id, "read_count", "read-1", "counter", "3", true};
    const auto result = runtime.verify("inventory", proposal->proposal_id, "read-1");
    std::cout << "model=" << proposal->model_id << " result=" << result.reason << '\n';
    return result.accepted ? 0 : 1;
}
