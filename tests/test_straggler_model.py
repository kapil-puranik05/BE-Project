"""Straggler features must not look ahead, and the generator must be repeatable."""

import pandas as pd

from straggler_model import build_features
from telemetry_generator import generate


def test_generator_is_repeatable():
    pd.testing.assert_frame_equal(generate(2, seed=1), generate(2, seed=1))


def test_features_ignore_later_rounds():
    df = generate(2, seed=1)
    early = df[df["round"] <= 5]
    pd.testing.assert_frame_equal(build_features(df).loc[early.index], build_features(early))
