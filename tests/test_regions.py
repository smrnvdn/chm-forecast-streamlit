"""Checks for regional snapshots, monthly filters and direct regional URLs."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.forecast_data import REGIONS, available_months, daily_summary, month_label, snapshot_path, validate_snapshot
from src.month_ahead import overlay_month_ahead
from src.presentation import forecast_matrix


class RegionSnapshotTests(unittest.TestCase):
    def test_sverdlovsk_corrected_forecast_preserves_actual_issue_dates(self) -> None:
        hourly = pd.read_csv(snapshot_path("sverdlovsk"), parse_dates=["date"])
        scenario = validate_snapshot(overlay_month_ahead(hourly, "sverdlovsk"), "sverdlovsk")
        december = scenario.loc[scenario.date.dt.to_period("M").eq("2026-12")]
        prior = december.loc[december.date.eq("2026-12-04")]
        future = december.loc[december.date.ge("2026-12-07")]
        self.assertEqual(len(prior), 12)
        self.assertEqual(future.date.nunique(), 18)
        self.assertTrue(prior.as_of_date.eq("2026-12-03").all())
        self.assertTrue(future.as_of_date.eq("2026-12-04").all())
        self.assertTrue(future.model_version.str.contains("2026-12-04", regex=False).all())
        self.assertTrue(december.load_history_last_month.eq("2026-10").all())
        self.assertFalse(december.fact_available.any())
        for date in ("2026-12-17", "2026-12-24"):
            day = future.loc[future.date.eq(date)]
            self.assertEqual(set(day.loc[day.is_predicted, "market_hour"]), {8, 9, 15, 16})

    def test_month_scenario_scores_new_fact_independently_of_daily_picks(self) -> None:
        hourly = pd.read_csv(snapshot_path("volgograd"), parse_dates=["date"])
        scenario = overlay_month_ahead(hourly, "volgograd")
        day = scenario.loc[scenario.date.eq(pd.Timestamp("2026-12-04"))]
        actual_hour = int(day.loc[day.is_predicted, "market_hour"].iloc[-1])
        daily_mask = hourly.date.eq(pd.Timestamp("2026-12-04"))
        hourly.loc[daily_mask, "is_actual"] = hourly.loc[daily_mask, "market_hour"].eq(actual_hour)
        checked = validate_snapshot(overlay_month_ahead(hourly, "volgograd"), "volgograd")
        result = checked.loc[checked.date.eq(pd.Timestamp("2026-12-04"))]
        self.assertEqual(int(result.is_actual.sum()), 1)
        self.assertTrue(result.hit_segment_2plus2.eq(1).all())
        expected = int(actual_hour in set(result.sort_values("probability", ascending=False).market_hour.head(2)))
        self.assertTrue(result.hit_at_2.eq(expected).all())

    def test_displayed_probabilities_sum_to_100_each_day(self) -> None:
        for code in REGIONS:
            with self.subTest(region=code):
                hourly = validate_snapshot(pd.read_csv(snapshot_path(code), parse_dates=['date']), code)
                matrix = forecast_matrix(hourly, 'probability')
                values = matrix.apply(lambda column: column.astype(str).str.extract(r'(\d+)%')[0].astype(float))
                self.assertTrue(values.sum(axis=1).eq(100).all())

    def test_all_snapshots_have_one_target_and_valid_attempts(self) -> None:
        expected_q4_2025 = {
            "sverdlovsk": (35, 42),
            "volgograd": (31, 46),
            "perm": (56, 58),
            "vologda": (30, 40),
            "kemerovo": (58, 58),
        }
        expected_months = [
            pd.Timestamp(f"2025-{month:02}-01") for month in (10, 11, 12)
        ] + [pd.Timestamp(f"2026-{month:02}-01") for month in range(1, 13)]
        expected_september = {
            "sverdlovsk": (14, 17),
            "volgograd": (7, 10),
            "perm": (6, 12),
            "vologda": (9, 14),
            "kemerovo": (21, 21),
        }
        for code in expected_q4_2025:
            with self.subTest(region=code):
                hourly = validate_snapshot(pd.read_csv(snapshot_path(code), parse_dates=["date"]), code)
                hourly["month_start"] = pd.to_datetime(hourly["month"] + "-01")
                daily = daily_summary(hourly)
                self.assertEqual(available_months(hourly), expected_months)
                q4_2025 = hourly.loc[hourly.date.dt.to_period("Q").eq(pd.Period("2025Q4"))]
                q4_daily = daily.loc[daily.date.dt.to_period("Q").eq(pd.Period("2025Q4"))]
                self.assertEqual(len(q4_daily), 64)
                self.assertEqual(len(q4_2025), 681 if code == "kemerovo" else 776)
                expected_history = (q4_2025.date.dt.to_period("M") - 2).astype(str)
                self.assertTrue(q4_2025.load_history_last_month.astype(str).eq(expected_history).all())
                self.assertEqual(
                    (int(q4_daily.hit_at_2.sum()), int(q4_daily.hit_segment_2plus2.sum())),
                    expected_q4_2025[code],
                )
                current_2026 = hourly.loc[hourly.date.dt.year.eq(2026)]
                current_2026_daily = daily.loc[daily.date.dt.year.eq(2026)]
                self.assertEqual(len(current_2026_daily), 229 if code == "kemerovo" else 226)
                self.assertEqual(len(current_2026), 2356 if code == "kemerovo" else 2752)
                matrix = forecast_matrix(hourly, REGIONS[code].score_kind)
                self.assertEqual(matrix.shape, (293, 17) if code == "kemerovo" else (290, 14))
                september = hourly.loc[hourly.date.dt.month.eq(9)]
                self.assertEqual(september.date.nunique(), 22)
                self.assertTrue(september.fact_available.all())
                self.assertTrue(september.groupby("date").is_actual.sum().eq(1).all())
                september_daily = daily.loc[daily.date.dt.month.eq(9)]
                self.assertEqual(
                    (int(september_daily.hit_at_2.sum()), int(september_daily.hit_segment_2plus2.sum())),
                    expected_september[code],
                )
                september_hours = (
                    set(range(5, 9)) | set(range(13, 18))
                    if code == "kemerovo"
                    else set(range(8, 16)) | set(range(18, 22))
                )
                self.assertEqual(set(september.market_hour), september_hours)
                self.assertTrue(september.groupby("date").is_predicted.sum().eq(4).all())
                self.assertEqual(len(forecast_matrix(september, "probability").attrs["actual_cells"]), 22)
                self.assertEqual(len(matrix.attrs["actual_cells"]), 289)
                october = hourly.loc[hourly.month.eq("2026-10")]
                self.assertEqual(october.date.nunique(), 22)
                self.assertTrue(october.fact_available.all())
                self.assertTrue(october[["hit_at_2", "hit_segment_2plus2"]].notna().all().all())
                self.assertTrue(october.load_history_last_month.eq("2026-08").all())
                october_hours = (set(range(5, 9)) | set(range(12, 18))) if code == "kemerovo" else set(range(8, 22))
                self.assertTrue(october.groupby("date").market_hour.agg(set).map(lambda hours: hours == october_hours).all())
                self.assertTrue(october.groupby("date").is_predicted.sum().eq(4 if code == "kemerovo" else 2).all())

    def test_volgograd_frozen_metrics_and_market_hour_mapping(self) -> None:
        hourly = validate_snapshot(pd.read_csv(snapshot_path("volgograd"), parse_dates=["date"]), "volgograd")
        daily = daily_summary(hourly)
        daily = daily.loc[daily.date.dt.year.eq(2026) & daily.fact_available]
        self.assertEqual((len(daily), int(daily.hit_at_2.sum()), int(daily.hit_segment_2plus2.sum())), (225, 105, 127))
        self.assertEqual(int(hourly.market_hour.min()), 8)
        self.assertEqual(int(hourly.market_hour.max()), 21)
        self.assertIn("probability", hourly.columns)
        self.assertIn("score", hourly.columns)
        self.assertTrue((hourly.groupby("date").probability.sum().sub(1).abs() < 1e-8).all())

        # Calibration and display formatting must never change m0399's picks.
        matrix = forecast_matrix(hourly, "probability")
        displayed_picks = matrix.attrs["predicted_cells"]
        self.assertEqual(len(displayed_picks), int(hourly.is_predicted.sum()))
        for (date, segment), part in hourly.groupby(["date", "segment"]):
            raw_top = set(part.sort_values(["score", "market_hour"], ascending=[False, True]).market_hour.head(2))
            calibrated_top = set(part.sort_values(["probability", "market_hour"], ascending=[False, True]).market_hour.head(2))
            marked = set(part.loc[part.is_predicted, "market_hour"])
            self.assertEqual(raw_top, calibrated_top, (date, segment))
            self.assertEqual(raw_top, marked, (date, segment))

    def test_perm_frozen_metrics_and_calibration_preserves_picks(self) -> None:
        hourly = validate_snapshot(pd.read_csv(snapshot_path("perm"), parse_dates=["date"]), "perm")
        daily = daily_summary(hourly)
        daily = daily.loc[daily.date.dt.year.eq(2026) & daily.fact_available]
        self.assertEqual((len(daily), int(daily.hit_at_2.sum()), int(daily.hit_segment_2plus2.sum())), (225, 134, 154))
        self.assertEqual(sorted(hourly.loc[hourly.date.dt.year.eq(2026), "month"].unique()), [f"2026-{m:02}" for m in range(1, 13)])
        self.assertTrue((hourly.load_history_last_month == (hourly.date.dt.to_period("M") - 2).astype(str)).all())
        for (_, _), part in hourly.groupby(["date", "segment"]):
            raw = set(part.sort_values(["score", "market_hour"], ascending=[False, True]).market_hour.head(2))
            self.assertEqual(raw, set(part.loc[part.is_predicted, "market_hour"]))

    def test_sverdlovsk_archive_uses_m2_and_corrected_metrics(self) -> None:
        hourly = validate_snapshot(pd.read_csv(snapshot_path("sverdlovsk"), parse_dates=["date"]), "sverdlovsk")
        daily = daily_summary(hourly)
        archive = daily.loc[daily.date.dt.year.eq(2026) & daily.date.lt("2026-09-01")]
        self.assertEqual((int(archive.hit_at_2.sum()), int(archive.hit_segment_2plus2.sum())), (90, 100))
        self.assertTrue((hourly.load_history_last_month == (hourly.date.dt.to_period("M") - 2).astype(str)).all())
        self.assertTrue(hourly.model_version.str.contains("M-2", regex=False).all())

    def test_vologda_frozen_metrics_probability_order_and_m2(self) -> None:
        hourly = validate_snapshot(pd.read_csv(snapshot_path("vologda"), parse_dates=["date"]), "vologda")
        archive = daily_summary(hourly).loc[lambda data: data.date.dt.year.eq(2026) & data.date.lt("2026-09-01")]
        self.assertEqual((len(archive), int(archive.hit_at_2.sum()), int(archive.hit_segment_2plus2.sum())), (161, 86, 90))
        self.assertTrue(hourly.model_version.eq("VOLOGDA-p000-420-no-wind-M-2").all())
        for _, day in hourly.groupby("date"):
            raw = day.sort_values(["score", "market_hour"], ascending=[False, True]).market_hour.tolist()
            probability = day.sort_values(["probability", "market_hour"], ascending=[False, True]).market_hour.tolist()
            self.assertEqual(raw, probability)
        september = hourly.loc[hourly.month.eq("2026-09")]
        self.assertTrue(september.load_history_last_month.eq("2026-07").all())
        self.assertTrue(september.forecast_issued_at.isna().all())
        self.assertEqual(int(september.is_predicted.sum()), 88)

    def test_vologda_rejects_wrong_history_and_probability_distribution(self) -> None:
        hourly = pd.read_csv(snapshot_path("vologda"), parse_dates=["date"])
        wrong_history = hourly.copy()
        wrong_history.loc[wrong_history.month.eq("2026-09"), "load_history_last_month"] = "2026-08"
        with self.assertRaisesRegex(ValueError, "M-2"):
            validate_snapshot(wrong_history, "vologda")
        wrong_probability = hourly.copy()
        wrong_probability.loc[0, "probability"] = 0.99
        with self.assertRaisesRegex(ValueError, "100%"):
            validate_snapshot(wrong_probability, "vologda")

    def test_unlabeled_future_style_day_has_no_false_accuracy(self) -> None:
        hourly = pd.read_csv(snapshot_path("volgograd"), parse_dates=["date"])
        one_day = hourly.loc[hourly.date.eq(pd.Timestamp("2026-09-30"))].copy()
        one_day["date"] = pd.Timestamp("2026-10-01")
        one_day["is_actual"] = 0
        one_day["hit_at_2"] = float("nan")
        one_day["hit_segment_2plus2"] = float("nan")
        checked = validate_snapshot(one_day, "volgograd")
        self.assertFalse(checked.fact_available.any())
        self.assertFalse(checked.is_actual.any())
        matrix = forecast_matrix(checked, "probability")
        self.assertEqual(len(matrix.attrs["actual_cells"]), 0)
        self.assertEqual(len(matrix.attrs["predicted_cells"]), 4)


class DashboardTests(unittest.TestCase):
    def test_leningrad_opens_audited_daily_forecast(self) -> None:
        app = self.make_app()
        app.query_params["region"] = "leningrad"
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.selectbox(key="forecast_region").value, "leningrad")
        self.assertIn("Ленинградской области", app.title[0].value)
        for extra_note in ("Суточные прогнозы показаны", "восстановлены по архивным отчётам", "Предварительный прогноз"):
            self.assertFalse(any(extra_note in caption.value for caption in app.caption))
        self.assertTrue(any("зоны «Запад»" in item.value for item in app.markdown))
        months = app.multiselect(key="forecast_months_leningrad")
        self.assertEqual(months.value, [pd.Timestamp("2026-12-01")])
        self.assertEqual(len(months.options), 24)
        self.assertEqual([metric.value for metric in app.metric], ["22", "—", "—"])
        matrix = app.dataframe[0].value
        self.assertEqual([row[:5] for row in matrix.index], pd.bdate_range("2026-12-01", "2026-12-30").strftime("%d.%m").tolist())
        self.assertEqual(matrix.iloc[-10][["11:00", "12:00", "17:00", "18:00"]].tolist(), ["1%", "3%", "37%", "57%"])
        self.assertEqual(matrix.iloc[-9:-4][["17:00", "18:00"]].values.tolist(), [["56%", "41%"], ["34%", "61%"], ["50%", "49%"], ["50%", "48%"], ["53%", "45%"]])
        self.assertEqual(matrix.iloc[-4:][["17:00", "18:00"]].values.tolist(), [["46%", "51%"], ["51%", "48%"], ["52%", "46%"], ["53%", "46%"]])
        self.assertTrue(matrix.apply(lambda column: column.str.extract(r"(\d+)%")[0].astype(float)).sum(axis=1).eq(100).all())
        for year, month_count, expected in (
            (2025, 12, ["247", "203/247 (82.2%)", "211/247 (85.4%)"]),
            (2026, 11, ["225", "180/225 (80.0%)", "190/225 (84.4%)"]),
        ):
            months.set_value([pd.Timestamp(year, month, 1) for month in range(1, month_count + 1)]).run()
            self.assertFalse(app.exception)
            self.assertEqual([metric.value for metric in app.metric[:3]], expected)

    def test_yaroslavl_opens_daily_december_snapshot(self) -> None:
        app = self.make_app()
        app.query_params["region"] = "yaroslavl"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="forecast_region").value, "yaroslavl")
        self.assertIn("Ярославской области", app.title[0].value)
        self.assertTrue(any("с 1 по 30 декабря" in caption.value for caption in app.caption))
        self.assertFalse(any("предварительный" in caption.value or "без плана зоны" in caption.value
                             for caption in app.caption))
        self.assertTrue(any("по плану потребления зоны «Центр»" in item.value for item in app.markdown))
        months = app.multiselect(key="forecast_months_yaroslavl")
        self.assertEqual(months.value, [pd.Timestamp("2026-12-01")])
        self.assertEqual(len(months.options), 24)
        self.assertEqual([metric.value for metric in app.metric[:3]], ["22", "—", "—"])
        matrix = app.dataframe[0].value
        self.assertEqual([row[:5] for row in matrix.index],
                         pd.bdate_range("2026-12-01", "2026-12-30").strftime("%d.%m").tolist())
        shown = matrix.apply(lambda column: column.str.extract(r"(\d+)%")[0].astype(float))
        self.assertTrue(shown.sum(axis=1).eq(100).all())
        hours = ["11:00", "12:00", "15:00", "17:00"]
        self.assertEqual(matrix[hours].tail(6).values.tolist(),
                         [["45%", "26%", "3%", "7%"]] + [["45%", "26%", "2%", "7%"]] * 2
                         + [["46%", "25%", "2%", "7%"]] * 3)
        months.set_value([pd.Timestamp(f"2026-{month:02d}-01") for month in range(1, 12)]).run()
        self.assertFalse(app.exception)
        self.assertEqual([metric.value for metric in app.metric[:3]], ["225", "151/225 (67.1%)", "154/225 (68.4%)"])

    def make_app(self) -> AppTest:
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20)

    def test_dashboard_only_opens_visible_regions(self) -> None:
        visible = ("nizhny_novgorod", "leningrad", "yaroslavl", "kemerovo")
        for code in (*REGIONS, "unknown"):
            with self.subTest(region=code):
                app = self.make_app()
                app.query_params["region"] = code
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(app.selectbox[0].options, [REGIONS[region].name for region in visible])
                expected = code if code in visible else visible[0]
                self.assertEqual(app.selectbox[0].value, expected)
                self.assertEqual(app.query_params["region"], [expected])
                self.assertEqual([metric.label for metric in app.metric], [
                    "Замерных дней", "Попадание модели при двух попытках", "2+2 на всех днях",
                ])

    def test_kemerovo_december_display_includes_reconstructed_days(self) -> None:
        app = self.make_app()
        app.query_params["region"] = "kemerovo"
        app.run()
        matrix = app.dataframe[0].value
        dates = pd.bdate_range("2026-12-01", "2026-12-30").strftime("%d.%m").tolist()
        self.assertEqual(matrix.index.str[:5].tolist(), dates)
        self.assertEqual([metric.value for metric in app.metric], ["22", "—", "—"])
        self.assertFalse(any("Месячный прогноз зафиксирован" in caption.value for caption in app.caption))
        self.assertFalse(any("прогноз восстановлен по архивным прогнозам погоды" in caption.value for caption in app.caption))
        shown = matrix.apply(lambda column: column.str.extract(r"(\d+)%")[0].astype(float))
        self.assertTrue(shown.sum(axis=1).eq(100).all())

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_direct_region_links_and_invalid_region(self) -> None:
        september_metrics = {
            "sverdlovsk": ["22", "14/22 (63.6%)", "17/22 (77.3%)"],
            "volgograd": ["22", "7/22 (31.8%)", "10/22 (45.5%)"],
            "perm": ["22", "6/22 (27.3%)", "12/22 (54.5%)"],
            "vologda": ["22", "9/22 (40.9%)", "14/22 (63.6%)"],
            "kemerovo": ["22", "21/22 (95.5%)", "21/22 (95.5%)"],
        }
        for code in september_metrics:
            with self.subTest(region=code):
                app = self.make_app()
                app.query_params["region"] = code
                app.query_params["other"] = "preserved"
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.radio), 0)
                self.assertEqual(app.selectbox(key="forecast_region").value, code)
                self.assertIn(REGIONS[code].genitive, app.title[0].value)
                self.assertEqual(app.query_params["region"], [code])
                self.assertEqual(app.query_params["other"], ["preserved"])
                self.assertEqual(app.metric[0].value, "22" if code == "kemerovo" else "19")
                self.assertEqual(app.metric[1].value, "—")
                self.assertEqual(app.multiselect(key=f"forecast_months_{code}").value, [pd.Timestamp("2026-12-01")])
                if code == "kemerovo":
                    self.assertFalse(any("Месячный прогноз зафиксирован" in caption.value for caption in app.caption))
                else:
                    self.assertTrue(any("4 по 30 декабря" in caption.value for caption in app.caption))
                app.multiselect(key=f"forecast_months_{code}").set_value([pd.Timestamp("2026-09-01")]).run()
                self.assertEqual([m.value for m in app.metric], september_metrics[code])
                q4_2025_labels = {month_label(pd.Timestamp(f"2025-{month:02}-01")) for month in (10, 11, 12)}
                self.assertTrue(q4_2025_labels.issubset(set(app.multiselect(key=f"forecast_months_{code}").options)))
                self.assertFalse(any("расчёт выполнен после окончания месяца с фактической погодой" in notice.value for notice in app.info))
        app = self.make_app()
        app.query_params["region"] = "unknown"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="forecast_region").value, "sverdlovsk")
        self.assertEqual(app.query_params["region"], ["sverdlovsk"])

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_url_change_in_existing_session(self) -> None:
        app = self.make_app().run()
        app.query_params["region"] = "perm"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="forecast_region").value, "perm")
        self.assertEqual([m.value for m in app.metric[:3]], ["19", "—", "—"])

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_switching_regions_preserves_each_snapshot(self) -> None:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        past = [pd.Timestamp(f"2026-{m:02}-01") for m in range(1, 9)]
        app.multiselect(key="forecast_months_sverdlovsk").set_value(past).run()
        self.assertEqual([m.value for m in app.metric], ["161", "90/161 (55.9%)", "100/161 (62.1%)"])

        app.selectbox(key="forecast_region").select("volgograd").run()
        app.multiselect(key="forecast_months_volgograd").set_value(past).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["161", "82/161 (50.9%)", "94/161 (58.4%)"])
        self.assertEqual(app.query_params["region"], ["volgograd"])

        app.multiselect(key="forecast_months_volgograd").set_value([pd.Timestamp("2026-08-01")]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "21")

        app.selectbox(key="forecast_region").select("sverdlovsk").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "19")
        self.assertEqual(app.query_params["region"], ["sverdlovsk"])

        app.selectbox(key="forecast_region").select("perm").run()
        app.multiselect(key="forecast_months_perm").set_value(past).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric[:3]], ["161", "99/161 (61.5%)", "113/161 (70.2%)"])
        self.assertEqual(app.query_params["region"], ["perm"])
        app.multiselect(key="forecast_months_perm").set_value([pd.Timestamp("2026-08-01")]).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "21")

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_mixed_months_count_all_published_facts(self) -> None:
        app = self.make_app().run()
        app.multiselect(key="forecast_months_sverdlovsk").set_value([pd.Timestamp(f"2026-{m:02}-01") for m in range(1, 10)]).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric[:3]], ["183", "104/183 (56.8%)", "117/183 (63.9%)"])
        self.assertFalse(any("161 из 183" in caption.value for caption in app.caption))
        app.multiselect(key="forecast_months_sverdlovsk").set_value([pd.Timestamp(f"2026-{m:02}-01") for m in range(1, 11)]).run()
        self.assertEqual([m.value for m in app.metric[:3]], ["205", "119/205 (58.0%)", "132/205 (64.4%)"])
        self.assertFalse(any("183 из 205" in caption.value for caption in app.caption))

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_amur_opens_october_and_can_compare_september(self) -> None:
        app = self.make_app()
        app.query_params["region"] = "amur"
        app.run()
        self.assertFalse(app.exception)
        self.assertIn("Амурской области", app.title[0].value)
        months = app.multiselect(key="forecast_months_amur")
        self.assertEqual(months.value, [pd.Timestamp("2026-12-01")])
        self.assertEqual(len(months.options), 24)
        self.assertEqual([m.value for m in app.metric], ["19", "—", "—"])
        self.assertTrue(any("4 по 30 декабря" in caption.value for caption in app.caption))
        self.assertEqual(len(app.radio), 0)
        months.set_value([pd.Timestamp("2026-10-01")]).run()
        self.assertEqual([m.value for m in app.metric], ["22", "12/22 (54.5%)", "16/22 (72.7%)"])
        october_matrix = app.dataframe[0].value
        self.assertEqual(len(october_matrix), 22)
        self.assertEqual(int(october_matrix.apply(lambda column: column.str.contains("✓")).sum().sum()), 16)
        self.assertTrue(october_matrix.apply(lambda column: column.str.extract(r"(\d+)%")[0].astype(float)).sum(axis=1).eq(100).all())

        months.set_value([pd.Timestamp("2026-09-01")]).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["22", "18/22 (81.8%)", "21/22 (95.5%)"])
        self.assertEqual(int(app.dataframe[0].value.apply(lambda column: column.str.startswith("✓ ")).sum().sum()), 21)

        app.multiselect(key="forecast_months_amur").set_value(
            [pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01")]
        ).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("исходный порядок часов" in caption.value for caption in app.caption))
        self.assertFalse(any("32 из 54" in caption.value for caption in app.caption))
        self.assertTrue(any("2025" in label for label in app.dataframe[0].value.index))

    def test_amur_snapshot_matches_approved_days_and_cutoffs(self) -> None:
        hourly = validate_snapshot(pd.read_csv(snapshot_path("amur"), parse_dates=["date"], float_precision="round_trip"), "amur")
        daily = daily_summary(hourly)
        self.assertEqual(len(daily), 473)
        self.assertEqual(len(hourly), 3927)
        self.assertEqual(int(daily.fact_available.sum()), 452)
        expected = {2025: (247, 103, 180), 2026: (205, 117, 153)}
        for year, metrics in expected.items():
            days = daily.loc[daily.date.dt.year.eq(year) & daily.fact_available]
            self.assertEqual((len(days), int(days.hit_at_2.sum()), int(days.hit_segment_2plus2.sum())), metrics)
        oct_hours = hourly.loc[hourly.month.eq("2026-10")]
        self.assertEqual(set(oct_hours.market_hour), {3, 4, 5, 6, 7, 12, 13, 14, 15, 16})
        self.assertTrue(oct_hours.load_history_last_month.eq("2026-08").all())
        self.assertEqual(len(forecast_matrix(oct_hours, "probability").attrs["predicted_cells"]), 88)
        self.assertTrue(hourly.groupby("date").display_percent.sum().eq(100).all())
        for _, day in hourly.groupby("date"):
            raw = day.sort_values(["score", "market_hour"], ascending=[False, True]).market_hour.tolist()
            scaled = day.sort_values(["probability", "market_hour"], ascending=[False, True]).market_hour.tolist()
            self.assertEqual(raw, scaled)
        self.assertTrue(oct_hours.forecast_issued_at.isna().all())

    @patch("src.forecast_data.VISIBLE_REGIONS", tuple(REGIONS))
    def test_vologda_months_metrics_and_september_matrix(self) -> None:
        app = self.make_app()
        app.query_params["region"] = "vologda"
        app.run()
        app.multiselect(key="forecast_months_vologda").set_value([pd.Timestamp("2026-09-01")]).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["22", "9/22 (40.9%)", "14/22 (63.6%)"])
        self.assertEqual(app.dataframe[0].value.shape, (22, 14))
        marked_hits = app.dataframe[0].value.apply(lambda column: column.astype(str).str.startswith("✓ ")).sum().sum()
        self.assertEqual(int(marked_hits), 14)
        vologda = pd.read_csv(snapshot_path("vologda"), parse_dates=["date"])
        september = vologda.loc[vologda.date.dt.month.eq(9)]
        self.assertEqual(len(forecast_matrix(september, "probability").attrs["actual_cells"]), 22)
        self.assertIn("Вологодской области", app.title[0].value)
        past = [pd.Timestamp(f"2026-{m:02}-01") for m in range(1, 9)]
        app.multiselect(key="forecast_months_vologda").set_value(past).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric[:3]], ["161", "86/161 (53.4%)", "90/161 (55.9%)"])
        app.multiselect(key="forecast_months_vologda").set_value(past+[pd.Timestamp("2026-09-01")]).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric[:3]], ["183", "95/183 (51.9%)", "104/183 (56.8%)"])
        self.assertFalse(any("161 из 183" in caption.value for caption in app.caption))


if __name__ == "__main__":
    unittest.main()
