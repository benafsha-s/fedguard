"""Shared fixtures for the FedGuard v2 tests (the v1 tests are self-contained)."""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_simulation import print_report  # noqa: E402
from src.drift import DriftConfig  # noqa: E402
from src.pipeline import V2Config, run_v2  # noqa: E402
from src.vfl_data import WorldConfig, generate_world  # noqa: E402


@pytest.fixture(scope="session")
def world():
    return generate_world(WorldConfig(seed=5, n_shared=3000, n_local=1500, n_test=4000, fraud_rate=0.01))


@pytest.fixture(scope="session")
def v2(tmp_path_factory):
    """One full (small) v2 run shared by every end-to-end test: PSI, VFL, personalization, drift, audit."""
    root = tmp_path_factory.mktemp("v2run")
    drift = DriftConfig(seed=1, events_per_day=400, archive_events=40000, eval_events=20000, fraud_rate=0.01)
    cfg = V2Config(seed=1, n_shared=24000, n_local=12000, n_test=30000, fraud_rate=0.01,
                   run_drift=True, drift=drift, verbose=False, data_dir=root / "data")
    result = run_v2(cfg)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_report(result)
    result.report_text = buf.getvalue()  # type: ignore[attr-defined]
    return result
