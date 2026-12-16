"""Region registry and validation for the shared forecast dashboard."""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd


MONTH_NAMES = (
    "Январь", "Февраль", "Март", "Апрель", "Май", "Июнь",
    "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь",
)


@dataclass(frozen=True)
class RegionConfig:
    name: str
    genitive: str
    snapshot_file: str
    model_label: str
    score_kind: str
    about_markdown: str
    matrix_caption: str
    month_ahead_scenario: bool = True

    @property
    def uses_month_ahead(self) -> bool:
        return self.score_kind == "probability" and self.month_ahead_scenario


# Adding a region requires only a checked snapshot and one registry entry;
# the selection, metrics and matrix stay shared across regions.
REGIONS = {
    "sverdlovsk": RegionConfig(
        name="Свердловская область",
        genitive="Свердловской области",
        snapshot_file="forecast_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""**CatBoost** оценивает вероятность часа максимума для Свердловской области. Модель учитывает календарь и сезонность, график замерных часов, почасовую цену РСВ, погоду и статистику завершённых периодов. CatBoost позволяет учитывать совместное влияние этих факторов и нелинейные зависимости между ними.

Для каждого прогнозируемого месяца используется история по месяц M−2 включительно: например, для сентября 2026 — по июль. Фактический ЧМ прогнозируемого месяца не участвует в расчёте.

Модель ранжирует допустимые часы каждого рабочего дня. При одном замерном интервале выбираются два часа; при двух — по два часа в каждом. Вероятности помогают оценить, на каких часах сосредоточен прогноз.

Показываются рабочие замерные дни. Прочерк означает час вне утверждённых замерных интервалов. Рыночный час h обозначает интервал [h−1, h) по МСК. Фактические ЧМ и показатели точности появляются после публикации результатов месяца.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума по модели. Синим отмечен прогноз; зелёным — фактический час максимума. Галочка означает попадание прогноза в факт.",
    ),
    "volgograd": RegionConfig(
        name="Волгоградская область",
        genitive="Волгоградской области",
        snapshot_file="forecast_volgograd_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""**CatBoost** прогнозирует форму почасовой нагрузки Волгоградской области. Модель учитывает календарь и сезонность, структуру замерных часов, почасовую цену РСВ и погодные условия. Это позволяет сравнивать часы с учётом условий конкретного дня и выбирать наиболее вероятное время максимума.

История для прогноза месяца M заканчивается месяцем M−2. Для сентября 2026 используется история по июль включительно. Фактический ЧМ прогнозируемого месяца не участвует в расчёте.

Оценки нагрузки преобразуются в оценочные вероятности по допустимым часам дня; их сумма до округления равна 100%. Порядок часов при этом сохраняется. При одном замерном интервале выбираются два часа; при двух — по два часа в каждом.

Показываются рабочие замерные дни. Прочерк означает час вне утверждённых замерных интервалов. Рыночный час h обозначает интервал [h−1, h) по МСК. Фактические ЧМ и показатели точности появляются после публикации результатов месяца.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума; за каждый день сумма до округления равна 100%. Синим отмечен прогноз; зелёным — фактический час максимума. Галочка означает попадание прогноза в факт. Часы указаны по рыночной нумерации МСК.",
    ),
    "perm": RegionConfig(
        name="Пермский край",
        genitive="Пермского края",
        snapshot_file="forecast_perm_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""**CatBoost** прогнозирует форму почасовой нагрузки Пермского края. Модель учитывает календарь и сезонность, структуру замерных часов, температуру, влажность, ветер и исторический профиль потребления. Эти факторы помогают учитывать как привычный суточный ритм, так и погодные условия конкретного дня.

История потребления и зависимые от неё признаки для месяца M заканчиваются месяцем M−2. Для сентября 2026 используется история по июль включительно.

Оценки нагрузки преобразуются в оценочные вероятности по допустимым часам дня; их сумма до округления равна 100%. Порядок часов при этом сохраняется. При одном замерном интервале выбираются два часа; при двух — по два часа в каждом.

Показываются рабочие замерные дни. Прочерк означает час вне утверждённых замерных интервалов. Рыночный час h обозначает интервал [h−1, h) по МСК. Фактические ЧМ и показатели точности появляются после публикации результатов месяца.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума; за каждый день сумма до округления равна 100%. Синим отмечен прогноз; зелёным — фактический час максимума. Галочка означает попадание прогноза в факт. Часы указаны по рыночной нумерации МСК.",
    ),
    "vologda": RegionConfig(
        name="Вологодская область",
        genitive="Вологодской области",
        snapshot_file="forecast_vologda_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""Модель оценивает, в какие часы наиболее вероятен максимум потребления в Вологодской области. Она учитывает сезонность, календарь, погоду, почасовую цену электроэнергии и закономерности потребления прошлых периодов.

В таблице показано распределение оценочных вероятностей по замерным часам: сумма за день до округления равна 100%. Синим выделены выбранные часы. При одном замерном интервале выбираются два часа, при двух — по два в каждом. Зелёным отмечен фактический максимум, галочкой — попадание прогноза.

Показываются рабочие замерные дни. Прочерк означает час вне замерных интервалов. Время указано по Москве: например, столбец «08:00» соответствует интервалу 07:00–08:00.

Фактические часы максимума и показатели точности появляются после публикации результатов месяца.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума; за каждый день сумма до округления равна 100%. Синим отмечен прогноз; зелёным — фактический час максимума. Галочка означает попадание прогноза в факт. Часы указаны по рыночной нумерации МСК.",
    ),
    "kemerovo": RegionConfig(
        name="Кемеровская область",
        genitive="Кемеровской области",
        snapshot_file="forecast_kemerovo_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""**CatBoost** оценивает, в какие часы наиболее вероятен максимум потребления Кемеровской области. Модель учитывает календарь и сезонность, замерные интервалы, температуру, влажность, ветер и исторический профиль нагрузки.

История потребления заканчивается за два месяца до прогнозируемого месяца: для сентября используется история по июль включительно.

В таблице показаны оценочные вероятности по допустимым часам дня; их сумма до округления равна 100%. При одном замерном интервале выбираются два часа, при двух — по два часа в каждом.

Показываются рабочие замерные дни. Прочерк означает час вне утверждённых интервалов. Синим выделен прогноз, зелёным — фактический максимум после публикации результатов. Время указано по Москве: «08:00» соответствует интервалу 07:00–08:00.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума; за каждый день сумма до округления равна 100%. Синим отмечен прогноз; зелёным — фактический час максимума. Галочка означает попадание прогноза в факт. Часы указаны по рыночной нумерации МСК.",
    ),
    "amur": RegionConfig(
        name="Амурская область",
        genitive="Амурской области",
        snapshot_file="forecast_amur_2026.csv",
        model_label="CatBoost",
        score_kind="probability",
        about_markdown="""**CatBoost** ранжирует возможные часы максимального потребления Амурской области. Модель учитывает календарь, погоду, привычный профиль нагрузки, а также плановую нагрузку и цену рынка на сутки вперёд.

Оценки модели пересчитываются в распределение оценочных вероятностей. По всем замерным часам дня сумма составляет 100%. При двух попытках выбираются два часа за день. По правилу 2+2 выбираются по два часа в каждом замерном интервале.

Синим отмечены выбранные часы. Зелёным показан опубликованный фактический максимум, галочкой отмечено попадание по 2+2. Время указано по Москве.""",
        matrix_caption="В ячейках — оценочные вероятности часа максимума. Сумма по замерным часам каждого дня составляет 100%. Синим выделены выбранные часы по 2+2, зелёным — опубликованный фактический максимум.",
    ),
    "yaroslavl": RegionConfig(
        name="Ярославская область",
        genitive="Ярославской области",
        snapshot_file="forecast_yaroslavl_2026.csv",
        model_label="Частотная модель с поправкой по зональному плану",
        score_kind="probability",
        about_markdown="""Модель оценивает, в какие замерные часы наиболее вероятен суточный максимум потребления электроэнергии в Ярославской области. Она учитывает сезонность, расписание замерных часов и опубликованные часы максимума за прошлые периоды. Если у двух часов близкие оценки, модель уточняет выбор по плану потребления зоны «Центр» на следующие сутки.

Оценочные вероятности по замерным часам каждого рабочего дня в сумме дают 100%. Правило двух попыток выбирает два часа на весь день. Правило 2+2 выбирает два часа в каждом замерном интервале. При одном интервале оба правила выбирают два часа.

Синим выделены выбранные часы, зелёным — опубликованный фактический максимум. Часы указаны по Москве: столбец «08:00» соответствует интервалу 07:00–08:00. Точность рассчитывается по датам с опубликованным фактическим часом максимума.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума. Синим выделены часы по правилу 2+2, зелёным — опубликованный фактический максимум. Галочка отмечает попадание.",
        month_ahead_scenario=False,
    ),
    "leningrad": RegionConfig(
        name="Ленинградская область",
        genitive="Ленинградской области",
        snapshot_file="forecast_leningrad_2026.csv",
        model_label="Прогноз по зональному плану и истории максимумов",
        score_kind="probability",
        about_markdown="""Модель оценивает, на какой замерный час рабочего дня придётся максимум потребления в Ленинградской области. Она учитывает почасовой план потребления зоны «Запад», календарь и историю часов максимума. Если план запаздывает, модель использует прогноз температуры, а при его отсутствии опирается на календарь и историю.

Для Hit@2 выбираются два часа с наибольшей оценочной вероятностью за день, для 2+2 — по два часа в каждом замерном интервале. Вероятности по всем замерным часам дня в сумме дают 100%. Синим выделены выбранные часы по правилу 2+2, зелёным — опубликованный фактический максимум.""",
        matrix_caption="В ячейках — оценочные вероятности часа максимума. Синим выделены часы по правилу 2+2, зелёным — опубликованный фактический максимум. Галочка отмечает попадание.",
        month_ahead_scenario=False,
    ),
    "nizhny_novgorod": RegionConfig(
        name="Нижегородская область",
        genitive="Нижегородской области",
        snapshot_file="forecast_nizhny_novgorod_2026.csv",
        model_label="Суточная модель с зональным планом",
        score_kind="probability",
        about_markdown="""Модель оценивает, на какой из замерных часов следующего рабочего дня придётся максимум потребления Нижегородской области. Она учитывает календарь, историю часов максимума, прогноз погоды и суточный план потребления зоны «Центр». Если план задерживается, прогноз рассчитывается по календарю, истории и погоде.

Оценочные вероятности по замерным часам каждого дня в сумме дают 100%. При двух попытках выбираются два наиболее вероятных часа дня. Режим 2+2 выбирает два часа в каждом замерном интервале.

Синим выделен выбор по правилу 2+2, зелёным — опубликованный фактический максимум. Галочка отмечает попадание по правилу 2+2. Все часы указаны по Москве.""",
        matrix_caption="В ячейках — оценочная вероятность часа максимума. Синим выделены часы по правилу 2+2, зелёным — опубликованный фактический максимум. Галочка отмечает попадание.",
        month_ahead_scenario=False,
    ),
}


# The dashboard temporarily shows a subset of the archived regions.
VISIBLE_REGIONS = ("nizhny_novgorod", "leningrad", "yaroslavl", "kemerovo")


def month_label(month: pd.Timestamp) -> str:
    """Return a readable Russian month name without a technical period code."""
    return f"{MONTH_NAMES[month.month - 1]} {month.year}"


def available_months(hourly: pd.DataFrame) -> list[pd.Timestamp]:
    """List only months for which the audited forecast snapshot has rows."""
    return sorted(hourly["month_start"].drop_duplicates().tolist())


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """Reduce repeated hourly audit fields to one record per working day."""
    return hourly.sort_values("date").drop_duplicates("date").copy()


def snapshot_path(region_code: str) -> Path:
    return Path(__file__).resolve().parents[1] / "data" / REGIONS[region_code].snapshot_file


def validate_snapshot(hourly: pd.DataFrame, region_code: str) -> pd.DataFrame:
    """Reject incomplete/misaligned snapshots before showing any metric."""
    config = REGIONS[region_code]
    required = {"date", "market_hour", "segment", "segment_count", "is_predicted",
                "is_actual", "hit_at_2", "hit_segment_2plus2", "load_history_last_month", "model_version"}
    required.add("probability" if config.score_kind == "probability" else "score")
    if region_code in {"amur", "leningrad"}:
        required.add("display_percent")
    if region_code == "amur":
        required.add("forecast_basis")
    missing = required.difference(hourly.columns)
    if missing:
        raise ValueError(f"Нет обязательных полей прогноза: {', '.join(sorted(missing))}")
    if hourly.empty or hourly.duplicated(["date", "market_hour"]).any():
        raise ValueError("Пустой прогноз или повторяющиеся дата/час")
    if not hourly.market_hour.between(1, 24).all():
        raise ValueError("Неверный рыночный час")
    for column in ("is_predicted", "is_actual"):
        if not hourly[column].isin([True, False, 0, 1]).all():
            raise ValueError(f"Неверный флаг {column}")
        hourly[column] = hourly[column].astype(bool)
    for column in ("hit_at_2", "hit_segment_2plus2"):
        if not hourly[column].dropna().isin([0, 1]).all():
            raise ValueError(f"Неверная метрика {column}")
    group = hourly.groupby("date")
    actual_count = group.is_actual.sum()
    if (actual_count.gt(1).any()
        or group.segment_count.nunique().ne(1).any()
        or group.segment.nunique().ne(group.segment_count.first()).any()
        or group.is_predicted.sum().ne(group.segment_count.first().mul(2)).any()
        or hourly.groupby(["date", "segment"]).is_predicted.sum().ne(2).any()
        or group.hit_at_2.nunique(dropna=False).ne(1).any()
        or group.hit_segment_2plus2.nunique(dropna=False).ne(1).any()):
        raise ValueError("Несогласованные часы, участки или дневные результаты")
    has_fact = actual_count.eq(1)
    metric = group[["hit_at_2", "hit_segment_2plus2"]].first()
    if metric.loc[has_fact].isna().any().any() or metric.loc[~has_fact].notna().any().any():
        raise ValueError("Дневные метрики должны быть заполнены только после публикации факта")
    hourly["fact_available"] = hourly.date.map(has_fact).astype(bool)
    value_col = "probability" if config.score_kind == "probability" else "score"
    if not np.isfinite(hourly[value_col].to_numpy(float)).all():
        raise ValueError("Прогноз содержит пустые/бесконечные оценки")
    if config.score_kind == "probability" and not hourly.probability.between(0, 1).all():
        raise ValueError("Вероятности вне диапазона 0–1")
    if config.score_kind == "probability" and not np.allclose(group.probability.sum(), 1, atol=1e-8):
        raise ValueError("Вероятности допустимых часов должны давать 100% за каждый день")
    expected_history_month = (hourly["date"].dt.to_period("M") - 2).astype(str)
    # The Sverdlovsk archive was rebuilt under this contract and keeps a
    # row-level audit field. Older regional archives may not expose that
    # historical metadata for completed months, so do not reject them here.
    if region_code in {"sverdlovsk", "vologda", "kemerovo", "yaroslavl", "leningrad", "nizhny_novgorod"} and not hourly["load_history_last_month"].astype(str).eq(expected_history_month).all():
        raise ValueError("Снимок нарушает правило M-2 для факта и зависимой истории")
    if region_code in {"amur", "leningrad"}:
        displayed = hourly.display_percent
        if (not displayed.between(0, 100).all() or not displayed.eq(displayed.round()).all()
            or not group.display_percent.sum().eq(100).all() or displayed.sub(100 * hourly.probability).abs().gt(1).any()):
            raise ValueError(f"Отображаемые вероятности для {config.genitive} должны давать 100% в каждой строке")
    if region_code == "amur":
        cold_start = hourly.date.lt("2025-03-01")
        history = hourly.load_history_last_month
        if (not history.loc[cold_start].isna().all()
            or not history.loc[~cold_start].eq(expected_history_month.loc[~cold_start]).all()
            or not hourly.forecast_basis.loc[cold_start].eq("common_cold_start").all()
            or not hourly.forecast_basis.loc[~cold_start].eq("interval_ranker").all()):
            raise ValueError("Снимок Амурской области нарушает правило M-2 или холодного старта")
    # Display rounding may create visual ties, but selected hours must always
    # remain the top two *unrounded* model scores inside each eligible segment.
    ranked_segments = hourly.sort_values(
        ["date", "segment", value_col, "market_hour"], ascending=[True, True, False, True], kind="stable"
    ).groupby(["date", "segment"], sort=False).head(2)
    expected = pd.MultiIndex.from_frame(ranked_segments[["date", "market_hour"]])
    selected = pd.MultiIndex.from_frame(hourly.loc[hourly.is_predicted, ["date", "market_hour"]])
    if len(expected.difference(selected)) or len(selected.difference(expected)):
        raise ValueError("Выбранные часы не совпадают с рейтингом модели")
    actual = hourly.loc[hourly.is_actual]
    global_top2 = hourly.sort_values(
        ["date", value_col, "market_hour"], ascending=[True, False, True], kind="stable"
    ).groupby("date", sort=False).head(2)
    actual_keys = pd.MultiIndex.from_frame(actual[["date", "market_hour"]])
    global_keys = pd.MultiIndex.from_frame(global_top2[["date", "market_hour"]])
    if (not np.array_equal(actual_keys.isin(global_keys).astype(int), actual.hit_at_2.to_numpy(dtype=int))
        or not np.array_equal(actual.is_predicted.to_numpy(dtype=int), actual.hit_segment_2plus2.to_numpy(dtype=int))):
        raise ValueError("Дневные метрики не совпадают с выбранными часами")
    return hourly
