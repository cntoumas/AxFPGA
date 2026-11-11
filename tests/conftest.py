import os

import pytest

os.environ.setdefault("AXFPGA_NO_CACHE", "1")
os.environ.setdefault("AXFPGA_BUDGET_FE", "24")      # small search budget for end-to-end tests
os.environ.setdefault("AXFPGA_LUT_BUDGET_FE", "8")


@pytest.fixture
def cache_on(tmp_path, monkeypatch):
    from axfpga import cache

    monkeypatch.delenv("AXFPGA_NO_CACHE", raising=False)
    monkeypatch.setenv("AXFPGA_CACHE", str(tmp_path / "cache"))
    cache.reset_stats()
    return cache
