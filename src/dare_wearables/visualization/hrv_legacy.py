"""Frozen historical IQR reference for retrospective plots and comparisons only.

Production extraction and aggregation must never import this module.
"""
import numpy as np
import pandas as pd

METRICS_TO_FILTER = ("rmssd", "mean_hr", "sdnn", "PIP")

def _empty_thresholds() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "subject",
            "metric",
            "threshold_lower",
            "threshold_upper",
            "threshold_median",
            "threshold_iqr",
        ]
    )



def _empty_discarded_by_night() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "subject",
            "day",
            "metric",
            "n_windows",
            "n_discarded",
            "percent_discarded",
            "threshold_lower",
            "threshold_upper",
            "threshold_median",
            "threshold_iqr",
        ]
    )



def filter_participant_hrv(
    hrv_df: pd.DataFrame,
    *,
    subject: str,
    metrics_to_filter: tuple[str, ...] = METRICS_TO_FILTER,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hrv_filtered = hrv_df.copy()
    hrv_filtered["subject"] = str(subject)

    available_metrics = [metric for metric in metrics_to_filter if metric in hrv_filtered.columns]
    if not available_metrics:
        return hrv_filtered.iloc[0:0].copy(), _empty_thresholds(), _empty_discarded_by_night()

    thresholds: list[dict[str, object]] = []

    for metric in available_metrics:
        metric_values = pd.to_numeric(hrv_filtered[metric], errors="coerce")
        metric_values = metric_values.mask(metric_values <= 0)
        hrv_filtered[metric] = metric_values

        valid_values = metric_values.dropna()
        outlier_col = f"{metric}_outlier"
        if valid_values.empty:
            hrv_filtered[outlier_col] = False
            continue

        metric_median = valid_values.median()
        metric_iqr = valid_values.quantile(0.75) - valid_values.quantile(0.25)
        threshold_upper = metric_median + 3 * metric_iqr
        threshold_lower = metric_median - 3 * metric_iqr

        outlier_mask = (
            metric_values.notna()
            & ((metric_values < threshold_lower) | (metric_values > threshold_upper))
        )
        hrv_filtered[outlier_col] = outlier_mask
        hrv_filtered.loc[outlier_mask, metric] = np.nan

        thresholds.append(
            {
                "subject": str(subject),
                "metric": metric,
                "threshold_lower": threshold_lower,
                "threshold_upper": threshold_upper,
                "threshold_median": metric_median,
                "threshold_iqr": metric_iqr,
            }
        )

    thresholds_df = pd.DataFrame(thresholds)
    discarded_by_night = _discarded_windows_by_night(
        hrv_filtered,
        subject=str(subject),
        available_metrics=available_metrics,
        thresholds_df=thresholds_df,
    )
    return hrv_filtered, thresholds_df, discarded_by_night



def _discarded_windows_by_night(
    hrv_filtered: pd.DataFrame,
    *,
    subject: str,
    available_metrics: list[str],
    thresholds_df: pd.DataFrame,
) -> pd.DataFrame:
    if "day" not in hrv_filtered.columns:
        return _empty_discarded_by_night()

    discarded_rows: list[pd.DataFrame] = []
    for metric in available_metrics:
        outlier_col = f"{metric}_outlier"
        if outlier_col not in hrv_filtered.columns:
            continue

        n_discarded_metric = (
            hrv_filtered.groupby("day")
            .agg(
                n_windows=(outlier_col, "size"),
                n_discarded=(outlier_col, "sum"),
            )
            .reset_index()
        )
        n_discarded_metric["percent_discarded"] = (
            n_discarded_metric["n_discarded"] / n_discarded_metric["n_windows"] * 100
        )
        n_discarded_metric["subject"] = str(subject)
        n_discarded_metric["metric"] = metric

        if not thresholds_df.empty:
            metric_thresholds = thresholds_df.loc[thresholds_df["metric"] == metric]
            if not metric_thresholds.empty:
                for threshold_col in (
                    "threshold_lower",
                    "threshold_upper",
                    "threshold_median",
                    "threshold_iqr",
                ):
                    n_discarded_metric[threshold_col] = metric_thresholds[threshold_col].iloc[0]

        for threshold_col in (
            "threshold_lower",
            "threshold_upper",
            "threshold_median",
            "threshold_iqr",
        ):
            if threshold_col not in n_discarded_metric.columns:
                n_discarded_metric[threshold_col] = np.nan

        discarded_rows.append(n_discarded_metric)

    if not discarded_rows:
        return _empty_discarded_by_night()

    out = pd.concat(discarded_rows, ignore_index=True)
    return out[
        [
            "subject",
            "day",
            "metric",
            "n_windows",
            "n_discarded",
            "percent_discarded",
            "threshold_lower",
            "threshold_upper",
            "threshold_median",
            "threshold_iqr",
        ]
    ]

