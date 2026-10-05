import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load():
    spec = importlib.util.spec_from_file_location("probe_first_command", Path(__file__).resolve().parents[1] / "scripts" / "probe_first_command.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_summarize_separates_a_cue_reading_policy_from_a_hedging_one():
    module = load()
    teachers = {0: [1.0, 0.0], 1: [-1.0, 0.0]}
    # a cue-reading policy follows each side's teacher; a hedging policy emits the mean on both sides
    reading = {"p1": {0: ([0.9, 0.1], teachers[0]), 1: ([-0.9, 0.1], teachers[1])}}
    hedging = {"p1": {0: ([0.0, 0.1], teachers[0]), 1: ([0.0, 0.1], teachers[1])}}
    records = [{"treatment": "retained", "cosine": 0.95}, {"treatment": "conflict", "cosine": 0.9}]
    read = module.summarize(records, reading); hedge = module.summarize(records, hedging)
    assert read["pairs"] == 1 and read["pair_difference_alignment_median"] == pytest.approx(1.0)
    assert read["pair_difference_ratio_median"] == pytest.approx(0.9)
    assert hedge["pair_command_difference_median"] == pytest.approx(0.0) and hedge["pair_difference_ratio_median"] == pytest.approx(0.0)
    assert read["cosine_median"] == pytest.approx(0.925) and set(read["by_treatment"]) == {"retained", "conflict"}


def test_summarize_skips_incomplete_pairs_and_handles_empty_input():
    module = load()
    summary = module.summarize([], {"p1": {0: ([1.0, 0.0], [1.0, 0.0])}})
    assert summary["n"] == 0 and summary["pairs"] == 0 and summary["cosine_median"] is None and summary["pair_command_difference_median"] is None
