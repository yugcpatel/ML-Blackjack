"""
validate_simulator.py
=====================
Validation script runner.
Delegates validation execution to `src.validation.validator`.
"""

from __future__ import annotations

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.validation.validator import (
    SEEDS,
    HANDS_PER_SEED,
    TOTAL_HANDS,
    run_validation,
    evaluate_all,
    evaluate_seed,
    make_env,
    format_table,
)
from src.validation.traces import play_sample_games, capture_example_traces

if __name__ == "__main__":
    out_path = os.path.join(_ROOT, "test_results", "milestone1_person1_deliverables.md")
    run_validation(output_md_path=out_path)
