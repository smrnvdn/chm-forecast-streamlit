"""Shared maximum-hour forecast dashboard for Russian regions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.forecast_data import (
    REGIONS, VISIBLE_REGIONS, available_months, daily_summary, month_label, snapshot_path, validate_snapshot,
)
from src.month_ahead import SCENARIO, overlay_month_ahead
from src.presentation import forecast_matrix, style_matrix


st.set_page_config(
    page_title="Прогноз часа максимума · регионы",
    page_icon=":material/bolt:",
    layout="wide",
)


@st.cache_data(show_spinner=False, max_entries=8)
def load_forecast_snapshot(region_code: str, file_mtime_ns: int, scenario_mtime_ns: int) -> pd.DataFrame:
    """Load one checked regional snapshot; mtime invalidates the file cache."""
    del file_mtime_ns, scenario_mtime_ns
    hourly = pd.read_csv(snapshot_path(region_code), parse_dates=["date"], float_precision="round_trip")
    if REGIONS[region_code].uses_month_ahead:
        hourly = overlay_month_ahead(hourly, region_code)
    hourly = validate_snapshot(hourly, region_code)
    if region_code == "kemerovo":
        hourly = hourly.loc[~hourly["date"].between("2026-12-23", "2026-12-31")].copy()
    hourly["month_start"] = hourly["date"].dt.to_period("M").dt.to_timestamp()
    return hourly


# Native bind="query-params" serializes format_func's Russian display labels
# and removes the default value. Explicit sync keeps stable ASCII region URLs
# for every selection, including the first region, without changing labels.
url_region = st.query_params.get("region")
if url_region not in VISIBLE_REGIONS:
    url_region = VISIBLE_REGIONS[0]
    st.query_params["region"] = url_region
if (
    st.session_state.get("_region_url") != url_region
    or st.session_state.get("forecast_region") not in VISIBLE_REGIONS
):
    st.session_state["forecast_region"] = url_region
    st.session_state["_region_url"] = url_region


def sync_region_url() -> None:
    selected = st.session_state["forecast_region"]
    if selected in VISIBLE_REGIONS:
        st.query_params["region"] = selected
        st.session_state["_region_url"] = selected


region_code = st.selectbox(
    "Регион",
    options=VISIBLE_REGIONS,
    format_func=lambda code: REGIONS[code].name,
    key="forecast_region",
    on_change=sync_region_url,
)
if region_code not in VISIBLE_REGIONS:
    st.error("Неизвестный регион")
    st.stop()
region = REGIONS[region_code]
st.title(f"Прогноз часа максимума для {region.genitive}")
st.caption(f"Модель: {region.model_label}")
try:
    source_mtime_ns = snapshot_path(region_code).stat().st_mtime_ns
    scenario_mtime_ns = (SCENARIO / f"{region_code}.csv").stat().st_mtime_ns if region.uses_month_ahead else 0
    hourly_all = load_forecast_snapshot(region_code, source_mtime_ns, scenario_mtime_ns)
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Не удалось загрузить проверенный прогноз региона: {exc}")
    st.stop()
months = available_months(hourly_all)
unverified_months = sorted(hourly_all.loc[~hourly_all.fact_available, "month_start"].unique())
default_months = [pd.Timestamp(unverified_months[-1] if unverified_months else months[-1])]

with st.expander("О модели и данных", expanded=False, icon=":material/info:"):
    st.markdown(region.about_markdown)

with st.container(border=True):
    selected_months = st.multiselect(
        "Месяцы прогноза",
        options=months,
        default=default_months,
        format_func=month_label,
        select_all=True,
        placeholder="Выберите один или несколько месяцев",
        wrap=False,
        key=f"forecast_months_{region_code}",
    )
    st.caption("Выберите один или несколько месяцев. Для дня с одним сегментом выдаются два часа, с двумя сегментами — по два часа в каждом.")

if not selected_months:
    st.warning("Выберите хотя бы один месяц, чтобы увидеть прогноз.", icon=":material/calendar_month:")
    st.stop()

hourly = hourly_all.loc[hourly_all["month_start"].isin(selected_months)].copy()
daily = daily_summary(hourly)
matrix = forecast_matrix(hourly, region.score_kind)
verified = daily.loc[daily.fact_available]

december = daily.loc[daily.month_start.eq(pd.Timestamp("2026-12-01"))]
monthly_days = december.loc[december.input_mode.eq("fixed_month_ahead")] if region.uses_month_ahead else december.iloc[:0]
if not monthly_days.empty:
    detail = "В расчёте использован прогноз погоды"
    if region_code in {"sverdlovsk", "volgograd", "vologda", "amur"}:
        detail += " и прогнозные оценки рыночных показателей"
    if region_code == "sverdlovsk":
        st.caption("Показаны рабочие дни с 4 по 30 декабря. Прогноз на 4 декабря сформирован 3 декабря, на 7–30 декабря — 4 декабря. " + detail + ".")
    else:
        start, end = monthly_days.date.min().day, monthly_days.date.max().day
        st.caption(f"Месячный прогноз зафиксирован 3 декабря: показаны рабочие дни с {start} по {end} декабря. " + detail + ".")
elif not region.month_ahead_scenario and not december.empty:
    if "forecast_status" in december and december.forecast_status.eq("hindcast_awaiting_label").any():
        groups = december.forecast_status.ne(december.forecast_status.shift()).cumsum()
        for _, period in december.groupby(groups, sort=False):
            status = period.forecast_status.iloc[0]
            if status == "hindcast_awaiting_label":
                first, last = period.date.min().day, period.date.max().day
                days = str(first) if first == last else f"{first}–{last}"
                st.caption(f"За {days} декабря показан ретроспективный пересчёт.")
            elif status in {"next_day_local", "preliminary_future"}:
                for entry in period[["date", "forecast_issued_at"]].itertuples(index=False):
                    issued = pd.Timestamp(entry.forecast_issued_at).tz_convert("Europe/Moscow")
                    if status == "preliminary_future":
                        st.caption(f"Предварительный прогноз на {entry.date.day} декабря рассчитан {issued:%d.%m} в {issued:%H:%M} МСК по резервной модели. Ожидается суточный план потребления.")
                    else:
                        st.caption(f"Прогноз на {entry.date.day} декабря рассчитан {issued:%d.%m} в {issued:%H:%M} МСК.")
    else:
        dates = december.date
        st.caption(f"Суточные прогнозы показаны на рабочие дни с {dates.min().day} по {dates.max().day} декабря.")
        if region_code == "yaroslavl":
            for day in december.loc[december.input_mode.eq("preliminary_calendar_frequency"), "date"]:
                st.caption(f"Прогноз на {day.day} декабря предварительный. Он рассчитан по истории максимумов без плана зоны «Центр».")

if "weather_mode" in december:
    restored = december.loc[december.weather_mode.eq("archived_day_ahead_forecast"), "date"]
    if not restored.empty:
        st.caption(f"За {restored.min().day}–{restored.max().day} декабря прогноз восстановлен по архивным прогнозам погоды.")

if "input_mode" in daily:
    ordered = daily.sort_values("date")
    reconstructed = ordered.input_mode.eq("archived_input_reconstruction")
    if reconstructed.any():
        ranges = []
        groups = reconstructed.ne(reconstructed.shift()).cumsum()
        for _, dates in ordered.loc[reconstructed, "date"].groupby(groups):
            first = dates.min().strftime("%d.%m.%Y")
            last = dates.max().strftime("%d.%m.%Y")
            ranges.append(first if first == last else f"{first}–{last}")
        st.caption(f"Прогнозы за {', '.join(ranges)} восстановлены по архивным отчётам.")
    preliminary = ordered.loc[ordered.input_mode.eq("preliminary_before_day_ahead"), "date"]
    for day in preliminary:
        st.caption(f"Предварительный прогноз на {day:%d.%m.%Y} рассчитан по прогнозу погоды до публикации суточного плана АТС.")

if "input_mode" in daily or "weather_mode" in daily:
    historical_weather = pd.Series(False, index=daily.index)
    for column in ("input_mode", "weather_mode"):
        if column in daily:
            historical_weather |= daily[column].isin(["archived_observation_proxy", "ideal_weather_proxy"])
    if historical_weather.any():
        st.caption("Для части выбранных дней показан ретроспективный расчёт с фактической погодой.")


def rate_text(values: pd.Series) -> str:
    return f"{int(values.sum())}/{len(values)} ({values.mean():.1%})" if len(values) else "—"

with st.container(horizontal=True):
    st.metric("Замерных дней", f"{len(daily)}", border=True)
    st.metric("Попадание модели при двух попытках", rate_text(verified["hit_at_2"]), border=True)
    st.metric("2+2 на всех днях", rate_text(verified["hit_segment_2plus2"]), border=True)

if verified.empty:
    if region.month_ahead_scenario:
        st.info("Прогноз на месяц с неизвестными фактическими часами максимума. Точность будет рассчитана после публикации фактических ЧМ.", icon=":material/schedule:")
    else:
        st.info("Фактические часы максимума и показатели точности появятся после публикации результатов.", icon=":material/schedule:")
elif len(verified) != len(daily):
    st.caption(f"Фактический час максимума опубликован для {len(verified)} из {len(daily)} выбранных дней; точность рассчитана только по этим дням.")

if region_code == "amur":
    cold_days = int(daily.forecast_basis.eq("common_cold_start").sum())
    if cold_days:
        st.caption(f"На {cold_days} датах января–февраля 2025 использован исходный порядок часов. Обучение модели начинается с марта.")

st.subheader("Итоговый прогноз")
if region.score_kind == "ranking_score":
    st.caption(region.matrix_caption)
    st.caption("Столбец «08:00» обозначает рыночный час № 8: интервал 07:00–08:00 МСК. Остальные столбцы читаются аналогично. Оценки ранжирования не являются вероятностями; большее значение соответствует более высокому месту часа в рейтинге.")
else:
    st.caption("В ячейках — оценочная вероятность часа максимума. Синим отмечены выбранные моделью часы. Часы указаны по рыночной нумерации МСК." if verified.empty else region.matrix_caption)
    st.caption("Столбец «08:00» обозначает рыночный час № 8: интервал 07:00–08:00 МСК. Остальные столбцы читаются аналогично. Проценты округлены; 0% не означает невозможность события.")
matrix_height = min(820, max(420, 74 + len(matrix) * 35))
st.dataframe(style_matrix(matrix), height=matrix_height, width="stretch")
