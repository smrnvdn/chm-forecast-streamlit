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
        self.assertEqual((len(daily), len(hourly)), (485, 5911))
        labeled = daily.loc[daily.fact_available]
        for year, expected in ((2025, (247, 200, 204)), (2026, (225, 180, 184))):
            period = labeled.loc[labeled.date.dt.year.eq(year)]
            self.assertEqual((len(period), period.hit_at_2.sum(), period.hit_segment_2plus2.sum()), expected)
        december = daily.loc[daily.date.ge("2026-12-01")]
        self.assertEqual(len(december), 13)
        self.assertEqual(december.date.max(), pd.Timestamp("2026-12-17"))
        self.assertTrue(december.iloc[:-1].forecast_status.eq("hindcast_awaiting_label").all())
        self.assertEqual(december.iloc[-1].forecast_status, "next_day_local")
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
        self.assertEqual([metric.value for metric in app.metric], ["13", "—", "—", "—"])
        captions = [item.value for item in app.caption]
        self.assertTrue(any("1–16 декабря" in caption and "ретроспективный" in caption for caption in captions))
        self.assertTrue(any("17 декабря" in caption and "20:55 МСК" in caption for caption in captions))
        self.assertEqual(len(app.dataframe[0].value), 13)
