import numpy as np
import pytest

from clima.compare import best_scale


def fake_sweep(crps_by_scale: dict[float, float], reference: float = 0.5) -> dict:
    strategies = {}
    for scale, value in crps_by_scale.items():
        crps = np.full((3, 2), value)
        crps[0] = 0.0
        strategies[f"ci={scale:g}"] = {"crps": crps.tolist(), "channels": ["z500", "t2m"]}
    return {"strategies": strategies, "reference": f"ci={reference:g}", "scales": {f"ci={s:g}": s for s in crps_by_scale}}


def test_best_scale_picks_lowest_crps():
    assert best_scale(fake_sweep({0.1: 2.0, 0.2: 1.5, 0.3: 1.7, 0.5: 1.9})) == 0.2
    assert best_scale(fake_sweep({0.1: 2.0, 0.5: 1.0})) == 0.5


def test_best_scale_ignores_lead_zero_and_missing_reference():
    sweep = fake_sweep({0.2: 1.0, 0.5: 2.0})
    sweep["strategies"]["ci=0.5"]["crps"][0] = [99.0, 99.0]
    assert best_scale(sweep) == 0.2
    sweep["reference"] = "otra"
    assert best_scale(sweep) is None


def test_best_scale_balances_variables_by_skill():
    sweep = fake_sweep({0.2: 1.0, 0.5: 1.0})
    sweep["strategies"]["ci=0.2"]["crps"] = [[0, 0], [90.0, 1.2], [90.0, 1.2]]
    sweep["strategies"]["ci=0.5"]["crps"] = [[0, 0], [100.0, 1.0], [100.0, 1.0]]
    assert best_scale(sweep) == pytest.approx(0.5)
