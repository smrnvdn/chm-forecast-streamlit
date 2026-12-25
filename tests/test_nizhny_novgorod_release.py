"""Regression tests for the approved Nizhny Novgorod snapshot."""

import hashlib
import json
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.forecast_data import REGIONS, daily_summary, snapshot_path, validate_snapshot
from src.presentation import forecast_matrix


class NizhnyNovgorodReleaseTests(unittest.TestCase):
    def test_signed_off_snapshot(self):
        code = "nizhny_novgorod"
        path = snapshot_path(code)
        manifest = json.loads(path.with_name(path.stem + "_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["sha256"])
        self.assertFalse(REGIONS[code].uses_month_ahead)
        hourly = validate_snapshot(pd.read_csv(path, parse_dates=["date"], float_precision="round_trip"), code)
        daily = daily_summary(hourly)
        self.assertEqual((len(daily), len(hourly)), (494, 6019))
        labeled = daily.loc[daily.fact_available]
        for year, expected in ((2025, (247, 200, 204)), (2026, (225, 180, 184))):
            period = labeled.loc[labeled.date.dt.year.eq(year)]
            self.assertEqual((len(period), period.hit_at_2.sum(), period.hit_segment_2plus2.sum()), expected)
        december = daily.loc[daily.date.ge("2026-12-01")]
        self.assertEqual(len(december), 22)
        self.assertEqual(december.date.max(), pd.Timestamp("2026-12-30"))
        self.assertEqual(december.forecast_status.value_counts().to_dict(), {"hindcast_awaiting_label": 15, "next_day_local": 3, "preliminary_future": 4})
        self.assertEqual(december.loc[december.date.eq("2026-12-18"), "forecast_status"].item(), "hindcast_awaiting_label")
        self.assertEqual(december.loc[december.date.eq("2026-12-21"), "forecast_status"].item(), "next_day_local")
        self.assertEqual(december.loc[december.date.eq("2026-12-22"), "forecast_status"].item(), "preliminary_future")
        self.assertEqual(december.loc[december.date.eq("2026-12-22"), "input_mode"].item(), "day_top2")
        self.assertEqual(december.loc[december.date.eq("2026-12-23"), "forecast_status"].item(), "hindcast_awaiting_label")
        self.assertEqual(december.loc[december.date.eq("2026-12-24"), "forecast_status"].item(), "next_day_local")
        self.assertEqual(december.loc[december.date.eq("2026-12-24"), "input_mode"].item(), "day_top2")
        for day_key, selected in (("2026-12-23", {10, 11, 15, 17}), ("2026-12-24", {10, 11, 17, 18})):
            new_day = hourly.loc[hourly.date.eq(day_key)]
            self.assertEqual(set(new_day.loc[new_day.is_global_top2, "market_hour"]), {10, 11})
            self.assertEqual(set(new_day.loc[new_day.is_predicted, "market_hour"]), selected)
        extra = december.loc[december.date.gt("2026-12-24")]
        self.assertEqual(extra.date.dt.day.tolist(), [25, 28, 29, 30])
        self.assertEqual(extra.input_mode.tolist(), ["zsp_shift_daily_18"] + ["day_top2"] * 3)
        self.assertFalse(december.fact_available.any())
        self.assertTrue(december[["hit_at_2", "hit_segment_2plus2"]].isna().all().all())
        matrix = forecast_matrix(hourly, "probability")
        displayed = matrix.apply(lambda column: column.str.extract(r"(\d+)%")[0].astype(float))
        self.assertTrue(displayed.sum(axis=1).eq(100).all())
        day = hourly.loc[hourly.date.eq("2026-12-17")]
        self.assertEqual(set(day.loc[day.is_global_top2, "market_hour"]), {10, 11})
        self.assertEqual(set(day.loc[day.is_predicted, "market_hour"]), {10, 11, 15, 17})

    def test_direct_region_url_shows_current_snapshot(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"))
        app.query_params["region"] = "nizhny_novgorod"
        app.run(timeout=25)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("Нижегородской области", app.title[0].value)
        self.assertEqual([metric.value for metric in app.metric], ["22", "—", "—"])
        captions = " ".join(item.value for item in app.caption)
        for text in ("ретроспективный пересчёт", "Прогноз на 17 декабря", "18 декабря",
                     "Прогноз на 21 декабря", "Предварительный прогноз", "резервной модели",
                     "Суточные прогнозы показаны на рабочие дни"):
            self.assertNotIn(text, captions)
        self.assertEqual(len(app.dataframe[0].value), 22)
