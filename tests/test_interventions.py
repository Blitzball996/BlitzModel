import pytest
import torch

from blitzmodel.forecast import cups
from blitzmodel.interventions import COST, PATHS, exact_risk, grid, predict, score


def test_analytic_risk_counts_only_attempts_before_first_impact():
    # Metal, wood, height levels 2 and 3. Only the latter is still airborne at step 3.
    x = torch.tensor([[0, 1, 0, 0, h, 0, 1, 0, 0, 0] for h in (.4, .6)])
    low, high = exact_risk(x)
    assert float(low[0]) == pytest.approx(float(torch.tensor(-1.7).sigmoid()))
    assert float(high[0]) == pytest.approx(float(torch.tensor(-.8).sigmoid()))
    assert float(low[-1] / low[0]) == pytest.approx(.18 * .34)
    assert float(high[-1] / high[0]) == pytest.approx(.18 * .34 * .68)
    torch.testing.assert_close(low[::2], low[1::2])
    torch.testing.assert_close(high[::2] * .68, high[1::2])


def test_analytic_labels_match_simulator_and_require_aligned_trials():
    train, test = cups(seed=1402)
    x, y = grid(train)
    u, v = grid(test)
    assert len(u) == 12 and len(torch.cat((x, u)).unique(dim=0)) == 60
    # Compare independent Bernoulli samples with the analytic probabilities.
    # 60 contexts x 32 trials per action. Tolerance > 4 times worst-case standard error.
    diff = torch.cat((y, v)) - exact_risk(torch.cat((x, u)))
    assert diff.mean(0).abs().max() < .05
    test[1][0, 0] = 1
    with pytest.raises(ValueError, match="interventions"):
        grid(test)


def test_effects_cancel_context_bias_and_cost_scores_actual_choices():
    truth = torch.tensor([[.5, .25, .5, .5, .5, .5, .5, .5]], dtype=torch.float64)
    oracle = (truth + COST).argmin(1)
    perfect = score(truth, truth + .1, oracle)
    assert perfect["effect_mae"] == pytest.approx(0.)
    assert perfect["risk_mae"] == pytest.approx(.1)
    assert perfect["mean_regret"] == 0 and perfect["choices"] == ["001"]
    blind = score(truth, torch.full_like(truth, .5), torch.tensor([0]))
    assert blind["effect_mae"] == pytest.approx(.25 * 7 / 28)
    assert blind["mean_regret"] == pytest.approx(.25 - .08)
    assert blind["optimal_count"] == 0
    with pytest.raises(ValueError, match="invalid predicted"):
        score(truth, truth * torch.nan, oracle)


def test_sort_by_action_for_effects_keep_planner_choice(monkeypatch):
    def mock_select(folder, state, mode):
        assert len(state) == 10
        return {"candidates": [dict(actions=list(path), risk=i / 10)
                               for i, path in reversed(list(enumerate(PATHS)))]}
    monkeypatch.setattr("blitzmodel.interventions.select", mock_select)
    risk, choice = predict(None, "ema", torch.zeros(1, 10))
    torch.testing.assert_close(risk[0], torch.arange(8, dtype=torch.float64) / 10)
    assert choice.tolist() == [7]
