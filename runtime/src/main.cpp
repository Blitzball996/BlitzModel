#include <iostream>
#include "blitz/runtime.hpp"

int main() {
    blitz::Runtime runtime;
    runtime.registry().register_model("blitz-controller", "planning,verification,tool_use");
    runtime.observe({"demo", "initial_observation", 1});
    const auto proposal = runtime.propose("demo-task", "inspect_and_verify");
    const auto verification = runtime.verify(proposal, "demo_evidence");
    std::cout << "accepted=" << (verification.accepted ? "true" : "false") << "\n";
    return verification.accepted ? 0 : 1;
}
