#include "blitz/runtime.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

using namespace blitz;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void routing() {
    ModelRegistry models;
    bool wrong_model_called = false;
    models.register_model("unrelated", {"file_reader"}, [&](const auto&, const auto&) {
        wrong_model_called = true;
        return Candidate{"wrong", 0.0};
    });
    auto fixed = [&](std::string id, Candidate candidate) {
        models.register_model(std::move(id), {"read"}, [candidate](const auto&, const auto&) {
            return candidate;
        });
    };
    fixed("bad1", {"nan", std::numeric_limits<double>::quiet_NaN()});
    fixed("bad2", {"negative", -1.0});
    fixed("bad3", {" ", 0.0});
    fixed("cheap", {"first", 0.2});
    fixed("z", {"last", 0.1});
    fixed("a", {"best", 0.1});
    models.register_model("error", {"read"}, [](const auto&, const auto&) -> Candidate {
        throw std::runtime_error("model unavailable");
    });
    models.register_model("abstain", {"read"}, [](const auto&, const auto&) { return std::nullopt; });
    Runtime runtime("s", std::move(models), [](const auto&) { return std::nullopt; },
                    [](const auto&, const auto&, const auto&) { return false; });
    require(!runtime.propose({"x", "count", "read"}), "missing task");
    require(runtime.observe("x", {"counter", "3", 1}), "observe");
    require(!runtime.propose({"x", "count", "read", 0.09}), "threshold");
    require(!runtime.propose({"x", "count", "read", 1.1}), "bad threshold");
    require(!runtime.propose({"x", "count", "unknown"}), "unsupported capability");
    auto result = runtime.propose({"x", "count", "read", 0.1});
    require(result && result->model_id == "a" && result->candidate.action == "best", "selection");
    require(!wrong_model_called, "capability filter");
}

ModelRegistry registry() {
    ModelRegistry models;
    models.register_model("reader", {"read"}, [](const Request&, const History& history) {
        return Candidate{"lookup:" + history.front().payload, 0.1};
    });
    return models;
}

struct Fixture {
    std::optional<Evidence> receipt;
    int checks = 0;
    Runtime runtime{"s", registry(),
        [&](const std::string& key) {
            if (key == "error") throw std::runtime_error("read failed");
            return receipt;
        },
        [&](const Proposal& proposal, const Evidence& evidence, const History& history) {
            ++checks;
            if (evidence.measurement == "error") throw std::runtime_error("check failed");
            return proposal.request.objective == "count" && evidence.source == "counter" &&
                   evidence.measurement == history.back().payload;
        }, 2};

    Fixture() {
        require(runtime.observe("x", {"counter", "3", 1}), "observe x");
        require(runtime.observe("y", {"counter", "8", 1}), "observe y");
    }

    Proposal issue(const std::string& key = "r", const std::string& task = "x") {
        auto proposal = runtime.propose({task, "count", "read"}).value();
        receipt = Evidence{"s", task, proposal.proposal_id, proposal.state_id,
                           proposal.candidate.action, key, "counter",
                           runtime.history(task).back().payload, true};
        return proposal;
    }
};

void memory() {
    Fixture f;
    auto& rt = f.runtime;
    const auto x = f.issue();
    const auto y = f.issue("r2", "y");
    require(x.candidate.action == "lookup:3" && y.candidate.action == "lookup:8", "task isolation");
    require(!rt.observe("x", {"sensor", "changed", 1}), "duplicate state");
    require(rt.observe("x", {"counter", "4", 2}), "state advance");
    require(rt.verify("y", y.proposal_id, "r2").accepted, "unrelated task invalidated");
    require(!rt.observe("x", {"counter", "5", 1}), "stale observation");
    require(rt.observe("x", {"counter", "5", 3}), "third state");
    require(rt.history("x").size() == 2 && rt.history("x").front().payload == "4", "memory limit");
    require(rt.history("missing").empty(), "unknown task");
}

void evidence() {
    auto reject = [](auto mutate, const char* message) {
        Fixture f;
        const auto proposal = f.issue();
        mutate(*f.receipt);
        require(!f.runtime.verify("x", proposal.proposal_id, "r").accepted, message);
    };
    reject([](Evidence& e) { e.session_id = "old"; }, "wrong session");
    reject([](Evidence& e) { e.task_id = "y"; }, "wrong task");
    reject([](Evidence& e) { ++e.proposal_id; }, "wrong proposal");
    reject([](Evidence& e) { ++e.state_id; }, "wrong state");
    reject([](Evidence& e) { e.action = "other"; }, "wrong action");
    reject([](Evidence& e) { e.receipt_id = "other"; }, "wrong receipt");
    reject([](Evidence& e) { e.source = "reader"; }, "self report");
    reject([](Evidence& e) { e.succeeded = false; }, "explicit failure");
    reject([](Evidence& e) { e.measurement = "anything"; }, "failed postcondition");
    reject([](Evidence& e) { e.measurement = " "; }, "blank measurement");
    Fixture f;
    auto proposal = f.issue();
    f.receipt.reset();
    require(!f.runtime.verify("x", proposal.proposal_id, "r").accepted, "missing receipt");
}

void replay() {
    Fixture f;
    auto& rt = f.runtime;
    const auto p = f.issue();
    require(!rt.verify("y", p.proposal_id, "r").accepted, "cross-task verification");
    require(rt.verify("x", p.proposal_id, "r").accepted, "valid");
    require(!rt.verify("x", p.proposal_id, "r").accepted, "same proposal accepted twice");
    auto other = f.issue("r", "y");
    require(!rt.verify("y", other.proposal_id, "r").accepted, "receipt accepted twice");
    const auto old = f.issue("r2");
    const auto fresh = f.issue("r3");
    require(!rt.verify("x", old.proposal_id, "r2").accepted, "superseded proposal");
    require(rt.observe("x", {"counter", "4", 2}), "new observation");
    require(!rt.verify("x", fresh.proposal_id, "r3").accepted, "stale proposal");
    require(f.checks == 1, "unexpected checker invocation");
}

void errors() {
    Fixture f;
    auto p = f.issue();
    require(!f.runtime.verify("x", p.proposal_id, "error").accepted, "reader exception");
    require(!f.runtime.verify("x", p.proposal_id, "r").accepted, "failed attempt reused");
    p = f.issue();
    f.receipt->measurement = "error";
    require(!f.runtime.verify("x", p.proposal_id, "r").accepted, "checker exception");
    p = f.issue("fresh");
    require(f.runtime.verify("x", p.proposal_id, "fresh").accepted, "failed to recover");

    bool rejected = false;
    try {
        Runtime invalid("s", registry(), {}, {});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "missing verifier");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::map<std::string, void (*)()> tests{
        {"routing", routing}, {"memory", memory}, {"evidence", evidence},
        {"replay", replay}, {"errors", errors}
    };
    try {
        tests.at(argv[1])();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
