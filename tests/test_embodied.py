import json

import numpy as np
import pytest

from blitzmodel.embodied import (DockingSim, TEST_SEEDS, TRAIN_SEEDS, fit_dynamics,
                                  main, propose, run_episode)


def test_dynamics_and_reset():
    assert set(TEST_SEEDS).isdisjoint(TRAIN_SEEDS)
    np.testing.assert_allclose(fit_dynamics(), [[.82, .82], [.055, .055]], atol=1e-10)
    sim = DockingSim("nominal")
    sim.reset(101)
    start = sim.observe()
    sim.execute([1., 0.])
    moved = sim.observe()
    sim.reset(101)
    np.testing.assert_array_equal(sim.observe(), start)
    sim.execute([-1., 0.])
    assert moved[0] > sim.observe()[0]
    sim.stop()
    with pytest.raises(RuntimeError):
        sim.execute([0., 0.])


def test_replay_and_recovery():
    result = run_episode(10000)
    assert result["success"] and result["reason"] == "docked"
    assert result["steps"] == len(result["trajectory"]) == result["attempted"]
    assert result == json.loads(json.dumps(run_episode(10000), allow_nan=False))
    transitions = result["trajectory"]
    assert transitions[1]["check"] == "mismatch"
    assert transitions[2]["check"] == "match"
    for i, t in enumerate(transitions):
        assert len(t["observation"]) == len(t["next_observation"]) == 6
        assert len(t["action"]) == 2 and max(map(abs, t["action"])) <= 1
        if i:
            assert transitions[i-1]["next_observation"] == t["observation"]
    assert run_episode(10000, policy="open", scenario="nominal")["success"]
    assert not run_episode(10000, policy="open", scenario="gust")["success"]
    assert run_episode(10000, max_steps=1)["reason"] == "budget"


def test_controller_gets_a_copy_and_real_post_gust_observations():
    seen = []

    def policy(obs):
        seen.append(obs.tolist())
        command = propose(obs, "pd")
        obs[:] = np.nan
        return command

    result = run_episode(10001, controller=policy)
    assert result["policy"] == "custom" and result["success"]
    assert seen == [row["observation"] for row in result["trajectory"]]
    assert seen[2] != result["trajectory"][1]["prediction"]
    assert result["trajectory"] == run_episode(10001, policy="pd")["trajectory"]


@pytest.mark.parametrize("command", [[2., 0.], [np.nan, 0.], [1.], [[0.], [0.]]])
def test_controller_cannot_bypass_checks(command):
    sim = DockingSim()
    result = run_episode(environment=sim, actuator=sim, controller=lambda obs: command)
    assert result["reason"] in ("action_limit", "invalid_plan")
    assert sim.stopped and sim.ticks == result["attempted"] == 0


def test_stop_on_stall_and_sensor_loss():
    sim = DockingSim("jam")
    result = run_episode(10000, environment=sim, actuator=sim)
    assert result["steps"] == 2 and result["reason"] == "repeated_mismatch"
    assert not result["success"] and sim.stopped

    class BrokenSensor(DockingSim):
        def observe(self):
            if self.ticks:
                raise OSError("no measurement")
            return super().observe()

    bad = BrokenSensor()
    result = run_episode(environment=bad, actuator=bad)
    assert result["reason"] == "adapter_error" and bad.stopped
    assert result["attempted"] == 1 and not result["trajectory"]


def test_limits_and_non_simulators_rejected_before_reset():
    sim = DockingSim()
    sim.simulation_only = False
    with pytest.raises(ValueError, match="simulation"):
        run_episode(environment=sim, actuator=sim)
    assert not hasattr(sim, "ticks")
    for n in (True, 0, 129):
        with pytest.raises(ValueError, match="max_steps"):
            run_episode(max_steps=n)


def test_cli_exports_without_overwriting(tmp_path):
    output = tmp_path / "episode.json"
    args = ["--out", str(output), "--seed", "132", "--scenario", "jam"]
    main(args)
    assert json.loads(output.read_text(encoding="utf-8")) == run_episode(132, scenario="jam")
    with pytest.raises(FileExistsError):
        main(args)
