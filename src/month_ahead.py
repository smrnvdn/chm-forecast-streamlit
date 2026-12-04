"""Show a frozen monthly scenario without changing the daily forecast archive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIO = Path(__file__).resolve().parents[1] / "data" / "month_ahead_202612"


def overlay_month_ahead(hourly: pd.DataFrame, code: str) -> pd.DataFrame:
    scenario = pd.read_csv(SCENARIO / f"{code}.csv", parse_dates=["date"], float_precision="round_trip")
    manifest = json.loads((SCENARIO / "manifest.json").read_text(encoding="utf-8"))
    if scenario.date.nunique() != manifest["working_days"] or scenario.duplicated(["date", "market_hour"]).any():
        raise ValueError("Неполный месячный прогноз")
    scenario["month"] = "2026-12"
    scenario["segment_count"] = scenario.groupby("date").segment.transform("nunique")
    scenario["model_version"] = hourly.model_version.iloc[-1]
    scenario["load_history_last_month"] = "2026-10"
    scenario["input_mode"] = "fixed_month_ahead"
    scenario["weather_mode"] = "fixed_month_ahead"
    scenario["forecast_status"] = "awaiting_actual_chm"
    scenario["forecast_issued_at"] = manifest["created_at_utc"]
    scenario["generated_at_utc"] = manifest["created_at_utc"]
    scenario["as_of_date"] = manifest["issue_date_msk"]
    scenario["issue_day"] = manifest["issue_date_msk"]
    correction = manifest.get("regions", {}).get(code, {}).get("correction")
    if correction:
        updated = scenario.date.ge(pd.Timestamp(correction["effective_from"]))
        scenario.loc[updated, "forecast_issued_at"] = correction["issued_at_utc"]
        scenario.loc[updated, "generated_at_utc"] = correction["issued_at_utc"]
        scenario.loc[updated, "as_of_date"] = correction["issue_date_msk"]
        scenario.loc[updated, "issue_day"] = correction["issue_date_msk"]
        scenario.loc[updated, "model_version"] = correction["model_version"]
    scenario["forecast_basis"] = "interval_ranker"
    scenario["market_input"] = "month_ahead_estimate"
    scenario["is_global_top2"] = False
    best = scenario.sort_values(["date", "score", "market_hour"], ascending=[True, False, True]).groupby("date").head(2)
    scenario.loc[best.index, "is_global_top2"] = True

    # If facts are later added to the main archive, independently evaluate
    # this scenario against the same official maximum, without copying hits.
    truth = hourly.loc[hourly.is_actual, ["date", "market_hour"]].set_index("date").market_hour
    if not truth.index.is_unique:
        raise ValueError("Повторяющийся фактический максимум")
    scenario["is_actual"] = scenario.market_hour.eq(scenario.date.map(truth))
    scenario["hit_at_2"] = np.nan
    scenario["hit_segment_2plus2"] = np.nan
    for day, group in scenario.groupby("date"):
        if day in truth.index:
            hour = int(truth.loc[day])
            scenario.loc[group.index, "hit_at_2"] = int(hour in set(group.loc[group.is_global_top2, "market_hour"]))
            scenario.loc[group.index, "hit_segment_2plus2"] = int(hour in set(group.loc[group.is_predicted, "market_hour"]))
    if code == "amur":
        scenario["display_percent"] = 0
        for _, group in scenario.groupby("date"):
            raw = group.probability * 100
            rounded = np.floor(raw).astype(int)
            remaining = 100 - int(rounded.sum())
            order = (raw - rounded).sort_values(ascending=False, kind="stable").index
            rounded.loc[order[:remaining]] += 1
            scenario.loc[group.index, "display_percent"] = rounded
    original = hourly.loc[~hourly.date.dt.to_period("M").eq("2026-12")]
    return pd.concat([original, scenario], ignore_index=True, sort=False)
