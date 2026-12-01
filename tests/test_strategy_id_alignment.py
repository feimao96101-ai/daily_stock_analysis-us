# -*- coding: utf-8 -*-
"""Screening strategies and agent analysis skills live in two directories by design
(screening rules vs. natural-language analysis skills). Keep their ids aligned."""

from pathlib import Path

import yaml

from src.services.screening.strategy import load_all_strategies

ROOT = Path(__file__).resolve().parents[1]
SCREENING_DIR = ROOT / "src/services/screening/strategies"
SKILL_DIR = ROOT / "strategies"


def _skill_ids() -> set[str]:
    ids = set()
    for path in SKILL_DIR.glob("*.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        ids.add(str(data.get("name") or path.stem))
    return ids


def test_every_screening_analysis_skill_exists():
    skills = _skill_ids()
    for sid, strategy in load_all_strategies(SCREENING_DIR).items():
        missing = [s for s in strategy.analysis_skills if s not in skills]
        assert not missing, f"{sid} references unknown skills {missing}"


def test_shared_ids_mean_the_same_strategy():
    skills = _skill_ids()
    for sid, strategy in load_all_strategies(SCREENING_DIR).items():
        if sid in skills:
            assert sid in strategy.analysis_skills, (
                f"screening strategy {sid!r} shares an id with a different analysis skill"
            )


def test_legacy_momentum_quality_screening_id_resolves():
    from src.services.screening_service import _resolve_legacy_strategy_id

    assert _resolve_legacy_strategy_id("momentum_quality") == "trend_quality"
    assert _resolve_legacy_strategy_id("dual_low") == "dual_low"
