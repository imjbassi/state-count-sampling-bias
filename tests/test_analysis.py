import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from analyze import (
    _spearman_arrays,
    bootstrap_ci,
    budget_trend,
    ceiling_report,
    coverage_control,
    load,
    paired_mode_difference,
    summarize,
)


def test_paired_mode_difference_recovers_direction():
    rows = []
    budgets = [100, 200, 400, 800]
    for seed in range(6):
        for mode in ("short", "subsample"):
            for i, n in enumerate(budgets):
                # short rises, subsample falls; the paired delta must be negative
                value = i if mode == "short" else -i
                rows.append({"seed": seed, "mode": mode, "method": "pca",
                             "n_frames": n, "k_bic": value})
    out = paired_mode_difference(pd.DataFrame(rows), n_boot=200, seed=7)
    assert len(out) == 1
    assert np.isclose(out.loc[0, "delta_rho"], -2.0)
    assert out.loc[0, "delta_ci_hi"] < 0


def test_paired_mode_difference_requires_both_modes():
    df = pd.DataFrame({
        "seed": [0, 1, 2], "mode": ["short"] * 3,
        "method": ["pca"] * 3, "n_frames": [100, 200, 400],
        "k_bic": [1, 2, 3],
    })
    assert paired_mode_difference(df, n_boot=20).empty


def _sweep_frame(seeds=5, budgets=(250, 500, 1000, 2000, 4000)):
    """Synthetic sweep where short and subsample both inflate monotonically."""
    rows = []
    for seed in range(seeds):
        for mode in ("short", "subsample"):
            for i, n in enumerate(budgets):
                rows.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "method": "pca",
                        "n_frames": n,
                        "k_bic": i if mode == "short" else 2 * i,
                        "k_aic": i,
                        "k_icl": i,
                        "k_silhouette": 3,
                        "k_elbow_gap": 3,
                    }
                )
    return pd.DataFrame(rows)


def test_spearman_arrays_handles_constant_inputs():
    assert np.isnan(_spearman_arrays([1, 1, 1], [1, 2, 3]))
    assert _spearman_arrays([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert _spearman_arrays([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_bootstrap_ci_is_deterministic_and_handles_edge_cases():
    a = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=0)
    b = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=0)
    assert a == b
    assert a[0] == pytest.approx(3.0)
    assert a[1] < 3.0 < a[2]
    assert bootstrap_ci([]) == (np.nan, np.nan, np.nan)
    single = bootstrap_ci([7.0])
    assert single[0] == 7.0 and np.isnan(single[1]) and np.isnan(single[2])


def test_summarize_reports_group_size_and_mean():
    df = _sweep_frame()
    out = summarize(
        df, "k_bic", group_cols=("mode", "method", "n_frames"), n_boot=100
    )
    assert set(out.columns) >= {"mode", "method", "n_frames", "mean", "n_seeds"}
    assert len(out) == 10
    assert out["n_seeds"].eq(5).all()
    short_4000 = out[(out["mode"] == "short") & (out["n_frames"] == 4000)]
    assert short_4000["mean"].iloc[0] == pytest.approx(4.0)


def test_budget_trend_recovers_perfect_monotone_inflation():
    df = _sweep_frame()
    trend = budget_trend(df, "k_bic")
    assert len(trend) == 2
    assert set(trend["mode"]) == {"short", "subsample"}
    for rho in trend["spearman_rho"]:
        assert rho == pytest.approx(1.0)
    assert (trend["rho_ci_lo"] > 0).all()
    assert (trend["n_seeds"] == 5).all()
    assert (trend["n_obs"] == 25).all()


def test_budget_trend_skips_groups_with_too_few_budgets_or_rows():
    # One budget only -> cannot estimate a rank trend.
    df = pd.DataFrame(
        {
            "seed": range(8),
            "mode": ["short"] * 8,
            "method": ["pca"] * 8,
            "n_frames": [1000] * 8,
            "k_bic": range(8),
        }
    )
    assert budget_trend(df, "k_bic").empty
    # Fewer than six rows -> also skipped.
    df2 = pd.DataFrame(
        {
            "seed": range(3),
            "mode": ["short"] * 3,
            "method": ["pca"] * 3,
            "n_frames": [250, 500, 750],
            "k_bic": [1, 2, 3],
        }
    )
    assert budget_trend(df2, "k_bic").empty


def test_coverage_control_pivots_both_modes():
    out = coverage_control(_sweep_frame())
    assert len(out) == 1
    assert {"spearman_rho_short", "spearman_rho_subsample"} <= set(out.columns)
    assert out["spearman_rho_short"].iloc[0] == pytest.approx(1.0)
    assert out["spearman_rho_subsample"].iloc[0] == pytest.approx(1.0)


def test_ceiling_report_counts_selections_at_or_above_the_search_limit():
    df = pd.DataFrame(
        {
            "mode": ["short"] * 3,
            "method": ["pca"] * 3,
            "k_bic": [3, 5, 5],
            "k_aic": [2, 2, 2],
        }
    )
    out = ceiling_report(df, kmax=5)
    assert set(out["criterion"]) == {"bic", "aic"}
    bic = out[out["criterion"] == "bic"].iloc[0]
    aic = out[out["criterion"] == "aic"].iloc[0]
    assert bic["ceiling_rate"] == pytest.approx(2 / 3)
    assert bic["n"] == 3
    assert aic["ceiling_rate"] == pytest.approx(0.0)


def test_load_coerces_metric_columns(tmp_path):
    src = tmp_path / "sweep.csv"
    pd.DataFrame(
        {
            "mode": ["short"],
            "k_bic": ["3"],
            "ari_bic": ["0.95"],
            "n_frames": ["1000"],
        }
    ).to_csv(src, index=False)
    df = load(src)
    assert df["k_bic"].dtype.kind in "if"
    assert df["ari_bic"].iloc[0] == pytest.approx(0.95)
