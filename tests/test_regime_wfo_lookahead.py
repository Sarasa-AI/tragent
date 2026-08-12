"""Lookahead / WFO fold-boundary tests for the ADX regime filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.optimize import _donchian_regime_mask_cache, iter_anchored_windows
from engine.regime_filter import compute_regime_components, compute_regime_mask
from tests.test_regime_filter import _strong_uptrend

# Default regime warmup (EMA 200 dominates).
_DEFAULT_WARMUP = 200
_N_SPOTS_PER_FOLD = 5
_N_BARS = 1000
_N_FOLDS = 5
_TRAIN_FRAC = 0.6


def _spot_indices(start: int, end: int, n: int, *, min_index: int) -> list[int]:
    """Evenly spaced indices in [max(start, min_index), end) — at least ``n`` if possible."""
    lo = max(start, min_index)
    hi = end - 1
    if hi < lo:
        return []
    if hi == lo:
        return [lo]
    # Inclusive endpoints plus interior points.
    idxs = np.linspace(lo, hi, num=min(n, hi - lo + 1), dtype=int)
    return sorted({int(i) for i in idxs})


class TestRegimeNoLookaheadAcrossWfoFolds:
    def test_truncate_future_matches_full_series_per_fold(self) -> None:
        """
        For each OOS fold, spot-check bars: regime at bar i with the full series
        must equal regime recomputed after deleting all bars after i.
        """
        df = _strong_uptrend(n=_N_BARS, seed=11)
        windows = iter_anchored_windows(_N_BARS, n_folds=_N_FOLDS, train_frac=_TRAIN_FRAC)
        assert len(windows) == _N_FOLDS

        full_mask = compute_regime_mask(df)
        full_comp = compute_regime_components(df)

        for w in windows:
            spots = _spot_indices(
                w.test_start,
                w.test_end,
                _N_SPOTS_PER_FOLD,
                min_index=_DEFAULT_WARMUP,
            )
            assert len(spots) >= _N_SPOTS_PER_FOLD, (
                f"fold={w.fold}: need >= {_N_SPOTS_PER_FOLD} spots in "
                f"[{w.test_start}:{w.test_end}), got {spots}"
            )
            for i in spots:
                prefix = df.iloc[: i + 1].reset_index(drop=True)
                trunc_mask = compute_regime_mask(prefix)
                trunc_comp = compute_regime_components(prefix)

                assert bool(full_mask.iloc[i]) == bool(trunc_mask.iloc[-1]), (
                    f"fold={w.fold} bar={i}: mask diverged "
                    f"full={full_mask.iloc[i]} trunc={trunc_mask.iloc[-1]}"
                )

                full_adx = full_comp.adx.iloc[i]
                trunc_adx = trunc_comp.adx.iloc[-1]
                if pd.isna(full_adx) and pd.isna(trunc_adx):
                    pass
                else:
                    assert full_adx == trunc_adx or (
                        not pd.isna(full_adx)
                        and not pd.isna(trunc_adx)
                        and abs(float(full_adx) - float(trunc_adx)) < 1e-10
                    ), f"fold={w.fold} bar={i}: ADX diverged"

                assert bool(full_comp.above_ema.iloc[i]) == bool(
                    trunc_comp.above_ema.iloc[-1]
                ), f"fold={w.fold} bar={i}: above_ema diverged"

                full_rank = full_comp.atr_pct_rank.iloc[i]
                trunc_rank = trunc_comp.atr_pct_rank.iloc[-1]
                if pd.isna(full_rank) and pd.isna(trunc_rank):
                    pass
                else:
                    assert full_rank == trunc_rank or (
                        not pd.isna(full_rank)
                        and not pd.isna(trunc_rank)
                        and abs(float(full_rank) - float(trunc_rank)) < 1e-10
                    ), f"fold={w.fold} bar={i}: atr_pct_rank diverged"

    def test_wfo_regime_cache_uses_fold_slice_lengths_only(self) -> None:
        """Regime cache is built on fold slices, never the full series length."""
        df = _strong_uptrend(n=_N_BARS, seed=3)
        windows = iter_anchored_windows(_N_BARS, n_folds=_N_FOLDS, train_frac=_TRAIN_FRAC)
        grid = {"adx_threshold": [25.0], "vol_percentile_min": [0.5]}

        for w in windows:
            df_train = df.iloc[w.train_start : w.train_end].reset_index(drop=True)
            df_test = df.iloc[w.test_start : w.test_end].reset_index(drop=True)

            train_cache = _donchian_regime_mask_cache(df_train, grid)
            test_cache = _donchian_regime_mask_cache(df_test, grid)

            train_mask = next(iter(train_cache.values()))
            test_mask = next(iter(test_cache.values()))

            assert len(df_train) == w.train_end - w.train_start
            assert len(df_test) == w.test_end - w.test_start
            assert len(train_mask) == len(df_train)
            assert len(test_mask) == len(df_test)
            assert len(train_mask) != _N_BARS or w.train_end == _N_BARS
            assert len(test_mask) < _N_BARS
