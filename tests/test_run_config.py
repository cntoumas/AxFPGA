"""RunConfig: defaults, environment variables, explicit arguments."""
import pytest

from axfpga.config import RunConfig


def test_environment_then_arguments(monkeypatch):
    for var in ("AXFPGA_GOAL", "AXFPGA_ALGORITHM", "AXFPGA_BUDGET_FE", "AXFPGA_BUDGET_S", "AXFPGA_SEED", "AXFPGA_JOBS",
                "AXFPGA_TECHNIQUES", "AXFPGA_THROUGH_REGISTERS", "AXFPGA_POPULATION", "AXFPGA_LUT_BUDGET_FE"):
        monkeypatch.delenv(var, raising=False)
    assert RunConfig.from_env() == RunConfig()
    monkeypatch.setenv("AXFPGA_BUDGET_FE", "50")
    monkeypatch.setenv("AXFPGA_TECHNIQUES", "trunc, loa")
    monkeypatch.setenv("AXFPGA_THROUGH_REGISTERS", "1")
    cfg = RunConfig.from_env(jobs=4, goal=None)
    assert (cfg.budget_fe, cfg.techniques, cfg.through_registers, cfg.jobs, cfg.goal) == (50, ("trunc", "loa"), True, 4, "area")
    assert RunConfig.from_env(budget_fe=7).budget_fe == 7


def test_unknown_goal_is_rejected():
    with pytest.raises(ValueError):
        RunConfig(goal="speed")
