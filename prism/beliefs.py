"""Belief engine: time-decayed Beta posteriors, changepoints, trend,
seasonality, and short-horizon forecasts, per hotel x aspect.

Public surface:
    compute_beliefs(evidence, reviews)          -> BeliefComputation
    belief_at(beliefs, hotel_id, aspect, month) -> BeliefPoint | None
    validate_beliefs(beliefs, events, seasonality) -> BeliefsValidationReport
    write_beliefs_parquet(df, path) / load_beliefs(path)
    write_events_parquet(df, path) / load_events(path)
    write_seasonality_parquet(df, path) / load_seasonality(path)
    build_beliefs(...)                          -> BeliefsBuildResult
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from prism import config
from prism.data_io import ValidationIssue
from prism.logging_utils import get_logger

logger = get_logger(__name__)

BELIEFS_COLUMNS: tuple[str, ...] = (
    "hotel_id",
    "aspect",
    "year_month",
    "pos_w",
    "neg_w",
    "post_mean",
    "ci_low",
    "ci_high",
    "n_eff",
    "regime_id",
    "forecast_mean",
    "forecast_low",
    "forecast_high",
)
EVENTS_COLUMNS: tuple[str, ...] = (
    "hotel_id",
    "aspect",
    "event_type",
    "at_month",
    "direction",
    "magnitude",
    "p_value",
)
SEASONALITY_COLUMNS: tuple[str, ...] = (
    "hotel_id",
    "aspect",
    "month_of_year",
    "effect",
    "p_value",
    "significant",
)

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"


def _pettitt_test(x: np.ndarray) -> tuple[int, float, float]:
    """Pettitt's (1979) single-changepoint test; returns (t_star, K, p_value)."""
    n = len(x)
    if n < 2:
        raise ValueError("Pettitt's test needs at least 2 observations.")
    ranks = stats.rankdata(x)
    cumulative_rank = np.cumsum(ranks)[:-1]
    t_values = np.arange(1, n)
    k_series = 2 * cumulative_rank - t_values * (n + 1)
    idx = int(np.argmax(np.abs(k_series)))
    k = float(k_series[idx])
    t_star = int(t_values[idx])
    p_value = min(1.0, 2.0 * np.exp(-6.0 * k**2 / (n**3 + n**2)))
    return t_star, k, float(p_value)


def _deseasonalize(values: np.ndarray, month_of_year: np.ndarray) -> np.ndarray:
    """Remove each calendar month's own mean effect from ``values``, keeping the original scale."""
    values = np.asarray(values, dtype=float)
    month_of_year = np.asarray(month_of_year)
    grand_mean = np.nanmean(values)
    series = pd.Series(values)
    month_effect = series.groupby(month_of_year).transform("mean").to_numpy() - grand_mean
    return values - month_effect


def _trend_test(t: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """OLS slope of ``values`` against ``t``; returns (slope, p_value)."""
    result = stats.linregress(t, values)
    return float(result.slope), float(result.pvalue)


def _decayed_beta_series(
    pos_w: np.ndarray, neg_w: np.ndarray, regime_ids: np.ndarray
) -> pd.DataFrame:
    """Time-decayed Beta(alpha, beta) posterior, one row per input month; resets at each regime change."""
    n = len(pos_w)
    decay = 0.5 ** (1.0 / config.BELIEF_HALF_LIFE_MONTHS)
    lower_q = (1.0 - config.BELIEF_CI_LEVEL) / 2.0
    upper_q = 1.0 - lower_q

    post_mean = np.empty(n)
    ci_low = np.empty(n)
    ci_high = np.empty(n)
    n_eff = np.empty(n)

    s_pos = s_neg = 0.0
    prev_regime = None
    for i in range(n):
        if regime_ids[i] != prev_regime:
            s_pos = s_neg = 0.0
            prev_regime = regime_ids[i]
        else:
            s_pos *= decay
            s_neg *= decay
        s_pos += float(pos_w[i])
        s_neg += float(neg_w[i])

        alpha = config.BELIEF_PRIOR_ALPHA + s_pos
        beta_param = config.BELIEF_PRIOR_BETA + s_neg
        post_mean[i] = alpha / (alpha + beta_param)
        ci_low[i] = stats.beta.ppf(lower_q, alpha, beta_param)
        ci_high[i] = stats.beta.ppf(upper_q, alpha, beta_param)
        n_eff[i] = s_pos + s_neg

    return pd.DataFrame(
        {"post_mean": post_mean, "ci_low": ci_low, "ci_high": ci_high, "n_eff": n_eff}
    )


def _seasonality_test(
    residuals: np.ndarray, month_of_year: np.ndarray
) -> tuple[float, float, dict[int, float]]:
    """Kruskal-Wallis test for a month-of-year effect; returns (p_value, spread, effect)."""
    residuals = np.asarray(residuals, dtype=float)
    month_of_year = np.asarray(month_of_year)

    groups = {
        int(m): residuals[month_of_year == m]
        for m in np.unique(month_of_year)
        if (month_of_year == m).any()
    }
    testable = {
        m: g for m, g in groups.items() if len(g) >= config.BELIEF_SEASONALITY_MIN_MONTH_BUCKET_N
    }
    if len(testable) < 2:
        return float("nan"), float("nan"), {}

    if np.concatenate(list(testable.values())).std() == 0.0:
        return float("nan"), float("nan"), {}

    _, p_value = stats.kruskal(*testable.values())
    testable_means = {m: float(g.mean()) for m, g in testable.items()}
    spread = max(testable_means.values()) - min(testable_means.values())
    effect = {m: float(g.mean()) for m, g in groups.items()}
    return float(p_value), float(spread), effect


def _is_significant_seasonality(p_value: float, spread: float, aspect: str) -> bool:
    """Seasonality significance gate: p-value AND (for ``overall`` only) a minimum effect size."""
    if pd.isna(p_value) or p_value >= config.BELIEF_SEASONALITY_ALPHA:
        return False
    if aspect == config.ASPECT_OVERALL:
        return spread >= config.BELIEF_SEASONALITY_MIN_SPREAD
    return True


_REQUIRED_EVIDENCE_COLUMNS: tuple[str, ...] = (
    "hotel_id", "aspect", "polarity", "review_date", "year_month",
)
_REQUIRED_REVIEWS_COLUMNS: tuple[str, ...] = ("hotel_id", "rating", "review_date")

_MONTH_GRID: pd.Index = pd.period_range(
    config.BELIEF_GRID_START, config.BELIEF_GRID_END, freq="M"
).astype(str)


def _monthly_weighted_counts(evidence_sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Credibility-weighted positive/negative evidence totals per grid month."""
    pos = (
        evidence_sub.loc[evidence_sub["polarity"] == 1]
        .groupby("year_month")["cred_weight"].sum()
        .reindex(_MONTH_GRID, fill_value=0.0)
    )
    neg = (
        evidence_sub.loc[evidence_sub["polarity"] == -1]
        .groupby("year_month")["cred_weight"].sum()
        .reindex(_MONTH_GRID, fill_value=0.0)
    )
    return pos.to_numpy(dtype=float), neg.to_numpy(dtype=float)


def _occurrence_time_arrays(occurrence_dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Calendar month-of-year and a numeric date ordinal, derived from ``occurrence_dates``."""
    return occurrence_dates.dt.month.to_numpy(), occurrence_dates.astype("int64").to_numpy(dtype=float)


def _scan_changepoint_and_trend(
    hotel_id: str, aspect: str, occurrence_dates: pd.Series, occurrence_values: np.ndarray
) -> tuple[Optional[dict], np.ndarray]:
    """Detect a single changepoint or, failing that, a trend; returns (event_or_None, regime_ids)."""
    regime_ids = np.zeros(len(_MONTH_GRID), dtype=int)
    n_months = occurrence_dates.dt.to_period("M").nunique()
    if n_months < config.BELIEF_MIN_MONTHS_FOR_SCAN:
        return None, regime_ids

    month_of_year, t_numeric = _occurrence_time_arrays(occurrence_dates)
    deseasonalized = _deseasonalize(occurrence_values, month_of_year)

    t_star, _, p_cp = _pettitt_test(deseasonalized)
    if p_cp < config.BELIEF_CHANGEPOINT_ALPHA:
        at_month = occurrence_dates.iloc[t_star].strftime("%Y-%m")
        before = deseasonalized[:t_star].mean()
        after = deseasonalized[t_star:].mean()
        direction = config.DIRECTION_UP if after > before else config.DIRECTION_DOWN
        event = {
            "hotel_id": hotel_id, "aspect": aspect,
            "event_type": config.EVENT_TYPE_CHANGEPOINT, "at_month": at_month,
            "direction": direction, "magnitude": float(after - before), "p_value": p_cp,
        }
        regime_ids = np.where(np.asarray(_MONTH_GRID) >= at_month, 1, 0)
        return event, regime_ids

    slope, p_trend = _trend_test(t_numeric, deseasonalized)
    if p_trend < config.BELIEF_TREND_ALPHA:
        direction = config.DIRECTION_UP if slope > 0 else config.DIRECTION_DOWN
        magnitude = slope * 1e9 * 60 * 60 * 24 * 30
        event = {
            "hotel_id": hotel_id, "aspect": aspect,
            "event_type": config.EVENT_TYPE_TREND, "at_month": _MONTH_GRID[-1],
            "direction": direction, "magnitude": float(magnitude), "p_value": p_trend,
        }
        return event, regime_ids

    return None, regime_ids


def _scan_seasonality(
    hotel_id: str, aspect: str, occurrence_dates: pd.Series, occurrence_values: np.ndarray
) -> Optional[pd.DataFrame]:
    """Kruskal-Wallis seasonality test on trend-residualized values; one row per testable month, or None."""
    if len(occurrence_values) < 2 * config.BELIEF_SEASONALITY_MIN_MONTH_BUCKET_N:
        return None

    month_of_year, t_numeric = _occurrence_time_arrays(occurrence_dates)
    slope, intercept, *_ = stats.linregress(t_numeric, occurrence_values)
    detrended = occurrence_values - (intercept + slope * t_numeric)

    p_value, spread, effect = _seasonality_test(detrended, month_of_year)
    if not effect:
        return None

    significant = _is_significant_seasonality(p_value, spread, aspect)
    rows = [
        {
            "hotel_id": hotel_id, "aspect": aspect, "month_of_year": month,
            "effect": effect.get(month, float("nan")), "p_value": p_value,
            "significant": significant,
        }
        for month in range(1, 13)
        if month in effect
    ]
    return pd.DataFrame(rows, columns=SEASONALITY_COLUMNS)


def _forecast_rows(
    hotel_id: str, aspect: str, grid_beliefs: pd.DataFrame
) -> Optional[pd.DataFrame]:
    """Extrapolate the last regime's posterior mean one quarter ahead, or None if insufficient history."""
    last_regime = grid_beliefs["regime_id"].iloc[-1]
    regime_rows = grid_beliefs[grid_beliefs["regime_id"] == last_regime]
    populated = regime_rows[(regime_rows["pos_w"] + regime_rows["neg_w"]) > 0]
    if len(populated) < config.BELIEF_MIN_MONTHS_FOR_FORECAST:
        return None

    x = np.arange(len(regime_rows), dtype=float)
    slope, intercept, *_ = stats.linregress(x, regime_rows["post_mean"].to_numpy())
    last_ci_width = float(regime_rows["ci_high"].iloc[-1] - regime_rows["ci_low"].iloc[-1])

    forecast_months = pd.period_range(
        _MONTH_GRID[-1], periods=config.BELIEF_FORECAST_HORIZON_MONTHS + 1, freq="M"
    ).astype(str)[1:]

    rows = []
    for horizon_index, year_month in enumerate(forecast_months, start=1):
        forecast_mean = float(np.clip(intercept + slope * (len(regime_rows) - 1 + horizon_index), 0.0, 1.0))
        half_width = (last_ci_width / 2.0) * (1.0 + config.BELIEF_FORECAST_WIDENING_RATE * horizon_index)
        rows.append(
            {
                "hotel_id": hotel_id, "aspect": aspect, "year_month": year_month,
                "pos_w": np.nan, "neg_w": np.nan, "post_mean": np.nan, "ci_low": np.nan,
                "ci_high": np.nan, "n_eff": np.nan, "regime_id": last_regime,
                "forecast_mean": forecast_mean,
                "forecast_low": float(np.clip(forecast_mean - half_width, 0.0, 1.0)),
                "forecast_high": float(np.clip(forecast_mean + half_width, 0.0, 1.0)),
            }
        )
    return pd.DataFrame(rows, columns=BELIEFS_COLUMNS)


def _compute_one_series(
    hotel_id: str, aspect: str, evidence_sub: pd.DataFrame, occurrence: pd.DataFrame
) -> tuple[pd.DataFrame, Optional[dict], Optional[pd.DataFrame]]:
    """Full changepoint/trend/seasonality/posterior pipeline for one (hotel, aspect-or-overall) series."""
    occurrence = occurrence.sort_values("review_date")
    event, regime_ids = _scan_changepoint_and_trend(
        hotel_id, aspect, occurrence["review_date"], occurrence["value"].to_numpy(dtype=float)
    )
    seasonality_df = _scan_seasonality(
        hotel_id, aspect, occurrence["review_date"], occurrence["value"].to_numpy(dtype=float)
    )

    pos_w, neg_w = _monthly_weighted_counts(evidence_sub)
    posterior = _decayed_beta_series(pos_w, neg_w, regime_ids)

    grid_beliefs = pd.DataFrame(
        {
            "hotel_id": hotel_id,
            "aspect": aspect,
            "year_month": _MONTH_GRID,
            "pos_w": pos_w,
            "neg_w": neg_w,
            "post_mean": posterior["post_mean"],
            "ci_low": posterior["ci_low"],
            "ci_high": posterior["ci_high"],
            "n_eff": posterior["n_eff"],
            "regime_id": regime_ids,
            "forecast_mean": np.full(len(_MONTH_GRID), np.nan),
            "forecast_low": np.full(len(_MONTH_GRID), np.nan),
            "forecast_high": np.full(len(_MONTH_GRID), np.nan),
        },
        columns=BELIEFS_COLUMNS,
    )

    forecast_df = _forecast_rows(hotel_id, aspect, grid_beliefs)
    beliefs_df = (
        pd.concat([grid_beliefs, forecast_df], ignore_index=True)
        if forecast_df is not None
        else grid_beliefs
    )
    return beliefs_df, event, seasonality_df


@dataclass
class BeliefComputation:
    """Return value of :func:`compute_beliefs`."""

    beliefs: pd.DataFrame
    events: pd.DataFrame
    seasonality: pd.DataFrame


def _empty_frame(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame({c: [] for c in columns})


def compute_beliefs(evidence: pd.DataFrame, reviews: pd.DataFrame) -> BeliefComputation:
    """Pure. Build beliefs/events/seasonality for every hotel x aspect-or-overall."""
    missing_evidence = [c for c in _REQUIRED_EVIDENCE_COLUMNS if c not in evidence.columns]
    if missing_evidence:
        raise ValueError(
            f"Evidence frame is missing required column(s) {missing_evidence}; expected the "
            f"credibility-weighted table from prism.evidence.load_evidence()."
        )
    missing_reviews = [c for c in _REQUIRED_REVIEWS_COLUMNS if c not in reviews.columns]
    if missing_reviews:
        raise ValueError(
            f"Reviews frame is missing required column(s) {missing_reviews}; expected the "
            f"normalized table from prism.data_io.load_reviews()."
        )

    evidence = evidence.copy()
    evidence["review_date"] = pd.to_datetime(evidence["review_date"])
    evidence["year_month"] = evidence["year_month"].astype(str)
    if "cred_weight" not in evidence.columns:
        evidence["cred_weight"] = 1.0

    reviews = reviews.copy()
    reviews["review_date"] = pd.to_datetime(reviews["review_date"])

    grid_start, grid_end = config.BELIEF_GRID_START, config.BELIEF_GRID_END
    out_of_grid = int(
        (~reviews["review_date"].dt.strftime("%Y-%m").between(grid_start, grid_end)).sum()
        + (~evidence["year_month"].between(grid_start, grid_end)).sum()
    )
    if out_of_grid:
        logger.warning(
            "%d review/evidence row(s) fall outside the configured belief grid "
            "(%s..%s) and will be excluded from monthly counts.",
            out_of_grid, grid_start, grid_end,
        )

    beliefs_parts: list[pd.DataFrame] = []
    events: list[dict] = []
    seasonality_parts: list[pd.DataFrame] = []

    hotel_ids = sorted(
        set(reviews["hotel_id"].dropna().unique()) | set(evidence["hotel_id"].dropna().unique())
    )
    for hotel_id in hotel_ids:
        hotel_evidence = evidence[evidence["hotel_id"] == hotel_id]
        hotel_reviews = reviews[reviews["hotel_id"] == hotel_id]
        aspects_present = sorted(str(a) for a in hotel_evidence["aspect"].dropna().unique())

        overall_occurrence = pd.DataFrame(
            {"review_date": hotel_reviews["review_date"], "value": hotel_reviews["rating"].astype(float)}
        )
        beliefs_df, event, season_df = _compute_one_series(
            hotel_id, config.ASPECT_OVERALL, hotel_evidence, overall_occurrence
        )
        beliefs_parts.append(beliefs_df)
        if event is not None:
            events.append(event)
        if season_df is not None:
            seasonality_parts.append(season_df)

        for aspect in aspects_present:
            aspect_evidence = hotel_evidence[hotel_evidence["aspect"] == aspect]
            aspect_occurrence = pd.DataFrame(
                {"review_date": aspect_evidence["review_date"], "value": aspect_evidence["polarity"].astype(float)}
            )
            beliefs_df, event, season_df = _compute_one_series(
                hotel_id, aspect, aspect_evidence, aspect_occurrence
            )
            beliefs_parts.append(beliefs_df)
            if event is not None:
                events.append(event)
            if season_df is not None:
                seasonality_parts.append(season_df)

    beliefs_out = (
        pd.concat(beliefs_parts, ignore_index=True) if beliefs_parts else _empty_frame(BELIEFS_COLUMNS)
    )
    events_out = pd.DataFrame(events, columns=EVENTS_COLUMNS) if events else _empty_frame(EVENTS_COLUMNS)
    seasonality_out = (
        pd.concat(seasonality_parts, ignore_index=True)
        if seasonality_parts
        else _empty_frame(SEASONALITY_COLUMNS)
    )
    logger.info(
        "Computed beliefs for %d hotel x aspect series (%d events, %d seasonality rows).",
        len(beliefs_out.groupby(["hotel_id", "aspect"])) if len(beliefs_out) else 0,
        len(events_out), len(seasonality_out),
    )
    return BeliefComputation(beliefs=beliefs_out, events=events_out, seasonality=seasonality_out)


@dataclass(frozen=True)
class BeliefPoint:
    """One (hotel, aspect, month) belief -- the unit `belief_at` returns."""

    hotel_id: str
    aspect: str
    year_month: str
    post_mean: float
    ci_low: float
    ci_high: float
    n_eff: float
    regime_id: int


def belief_at(
    beliefs_df: pd.DataFrame, hotel_id: str, aspect: str, month: str
) -> Optional[BeliefPoint]:
    """Look up one (hotel, aspect, month) belief; returns None if absent."""
    match = beliefs_df[
        (beliefs_df["hotel_id"] == hotel_id)
        & (beliefs_df["aspect"] == aspect)
        & (beliefs_df["year_month"] == month)
    ]
    if match.empty:
        return None
    row = match.iloc[0]
    return BeliefPoint(
        hotel_id=row["hotel_id"], aspect=row["aspect"], year_month=row["year_month"],
        post_mean=row["post_mean"], ci_low=row["ci_low"], ci_high=row["ci_high"],
        n_eff=row["n_eff"], regime_id=row["regime_id"],
    )


@dataclass
class BeliefsValidationReport:
    """Aggregated validation outcome across the beliefs/events/seasonality artifacts."""

    n_series: int
    n_events: int
    n_seasonality_significant: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == _SEVERITY_WARNING]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            "Beliefs validation report",
            f"  hotel x aspect series : {self.n_series}",
            f"  events                : {self.n_events}",
            f"  significant seasonality rows : {self.n_seasonality_significant}",
            f"  errors                : {len(self.errors)}",
            f"  warnings              : {len(self.warnings)}",
        ]
        for issue in self.issues:
            lines.append(f"    - {issue}")
        return "\n".join(lines)


def validate_beliefs(
    beliefs_df: pd.DataFrame, events_df: pd.DataFrame, seasonality_df: pd.DataFrame
) -> BeliefsValidationReport:
    """Schema and invariant checks across the beliefs/events/seasonality artifacts."""
    issues: list[ValidationIssue] = []

    missing_beliefs = [c for c in BELIEFS_COLUMNS if c not in beliefs_df.columns]
    missing_events = [c for c in EVENTS_COLUMNS if c not in events_df.columns]
    missing_season = [c for c in SEASONALITY_COLUMNS if c not in seasonality_df.columns]
    for name, missing in (("beliefs", missing_beliefs), ("events", missing_events), ("seasonality", missing_season)):
        if missing:
            issues.append(
                ValidationIssue(_SEVERITY_ERROR, "missing_columns", f"{name} is missing column(s): {missing}.")
            )
    if missing_beliefs or missing_events or missing_season:
        for issue in issues:
            logger.error("%s", issue)
        return BeliefsValidationReport(n_series=0, n_events=0, n_seasonality_significant=0, issues=issues)

    n_null_hotel = int(
        beliefs_df["hotel_id"].isna().sum() + events_df["hotel_id"].isna().sum()
        + seasonality_df["hotel_id"].isna().sum()
    )
    if n_null_hotel:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "null_hotel_id", "hotel_id is null.", n_null_hotel))

    n_dupe = int(beliefs_df.duplicated(subset=["hotel_id", "aspect", "year_month"]).sum())
    if n_dupe:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "duplicate_belief_key",
                            "Duplicate (hotel_id, aspect, year_month) in beliefs.", n_dupe)
        )

    bad_event_types = set(events_df["event_type"].dropna().unique()) - set(config.VALID_EVENT_TYPES)
    if bad_event_types:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_event_type",
                            f"event_type outside {list(config.VALID_EVENT_TYPES)}: {sorted(bad_event_types)}.")
        )
    bad_directions = set(events_df["direction"].dropna().unique()) - set(config.VALID_DIRECTIONS)
    if bad_directions:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_direction",
                            f"direction outside {list(config.VALID_DIRECTIONS)}: {sorted(bad_directions)}.")
        )

    event_p = pd.to_numeric(events_df["p_value"], errors="coerce")
    season_p = pd.to_numeric(seasonality_df["p_value"], errors="coerce")
    n_bad_p = int(((event_p < 0.0) | (event_p > 1.0)).sum() + ((season_p < 0.0) | (season_p > 1.0)).sum())
    if n_bad_p:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "invalid_p_value", "p_value outside [0, 1].", n_bad_p))

    month = pd.to_numeric(seasonality_df["month_of_year"], errors="coerce")
    n_bad_month = int(((month < 1) | (month > 12)).sum())
    if n_bad_month:
        issues.append(
            ValidationIssue(_SEVERITY_ERROR, "invalid_month_of_year", "month_of_year outside [1, 12].", n_bad_month)
        )

    n_neg_regime = int((pd.to_numeric(beliefs_df["regime_id"], errors="coerce") < 0).sum())
    if n_neg_regime:
        issues.append(ValidationIssue(_SEVERITY_ERROR, "negative_regime_id", "regime_id is negative.", n_neg_regime))

    n_hotels_total = len(
        set(beliefs_df["hotel_id"].dropna()) | set(events_df["hotel_id"].dropna())
        | set(seasonality_df["hotel_id"].dropna())
    )
    if n_hotels_total:
        overall_events = events_df[events_df["aspect"] == config.ASPECT_OVERALL]
        n_event_hotels = overall_events["hotel_id"].nunique()
        if n_event_hotels > 0.5 * n_hotels_total:
            issues.append(
                ValidationIssue(_SEVERITY_WARNING, "unusually_high_overall_event_rate",
                                f"{n_event_hotels}/{n_hotels_total} hotels have an overall-level "
                                f"changepoint/trend event; expected a minority.")
            )
        if "significant" in seasonality_df.columns:
            overall_sig = seasonality_df[
                (seasonality_df["aspect"] == config.ASPECT_OVERALL) & seasonality_df["significant"]
            ]
            n_sig_hotels = overall_sig["hotel_id"].nunique()
            if n_sig_hotels > 0.5 * n_hotels_total:
                issues.append(
                    ValidationIssue(_SEVERITY_WARNING, "unusually_high_overall_seasonality_rate",
                                    f"{n_sig_hotels}/{n_hotels_total} hotels have significant "
                                    f"overall-level seasonality; expected a minority.")
                )

    n_series = len(beliefs_df.groupby(["hotel_id", "aspect"])) if len(beliefs_df) else 0
    n_sig = int(seasonality_df["significant"].sum()) if "significant" in seasonality_df.columns else 0
    report = BeliefsValidationReport(
        n_series=n_series, n_events=len(events_df), n_seasonality_significant=n_sig, issues=issues
    )
    for issue in issues:
        log = logger.error if issue.severity == _SEVERITY_ERROR else logger.warning
        log("%s", issue)
    return report


def write_beliefs_parquet(df: pd.DataFrame, path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.BELIEFS_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d belief rows to %s", len(df), out)
    return out


def load_beliefs(path: Union[str, Path, None] = None) -> pd.DataFrame:
    p = Path(path or config.BELIEFS_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Beliefs not found at {p}. Run scripts/06_beliefs.py first.")
    df = pd.read_parquet(p)
    logger.info("Loaded %d belief rows from %s", len(df), p)
    return df


def write_events_parquet(df: pd.DataFrame, path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.EVENTS_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d event rows to %s", len(df), out)
    return out


def load_events(path: Union[str, Path, None] = None) -> pd.DataFrame:
    p = Path(path or config.EVENTS_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Events not found at {p}. Run scripts/06_beliefs.py first.")
    df = pd.read_parquet(p)
    logger.info("Loaded %d event rows from %s", len(df), p)
    return df


def write_seasonality_parquet(df: pd.DataFrame, path: Union[str, Path, None] = None) -> Path:
    out = Path(path or config.SEASONALITY_PARQUET_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info("Wrote %d seasonality rows to %s", len(df), out)
    return out


def load_seasonality(path: Union[str, Path, None] = None) -> pd.DataFrame:
    p = Path(path or config.SEASONALITY_PARQUET_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Seasonality not found at {p}. Run scripts/06_beliefs.py first.")
    df = pd.read_parquet(p)
    logger.info("Loaded %d seasonality rows from %s", len(df), p)
    return df


class BeliefsIntegrityError(RuntimeError):
    """Raised when computed beliefs violate a hard invariant."""

    def __init__(self, report: BeliefsValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Beliefs failed {len(report.errors)} integrity check(s): "
            + "; ".join(i.code for i in report.errors)
        )


@dataclass
class BeliefsBuildResult:
    """Return value of :func:`build_beliefs`."""

    beliefs: pd.DataFrame
    events: pd.DataFrame
    seasonality: pd.DataFrame
    report: BeliefsValidationReport
    beliefs_path: Optional[Path]
    events_path: Optional[Path]
    seasonality_path: Optional[Path]


def build_beliefs(
    reviews: Optional[pd.DataFrame] = None,
    evidence: Optional[pd.DataFrame] = None,
    reviews_path: Union[str, Path, None] = None,
    evidence_path: Union[str, Path, None] = None,
    beliefs_out: Union[str, Path, None] = None,
    events_out: Union[str, Path, None] = None,
    seasonality_out: Union[str, Path, None] = None,
    write: bool = True,
    strict: bool = True,
) -> BeliefsBuildResult:
    """Full belief-engine build: reviews + weighted evidence -> three artifacts."""
    config.ensure_directories()

    from prism import data_io
    from prism import evidence as evidence_mod

    reviews_df = reviews if reviews is not None else data_io.load_reviews(reviews_path)
    evidence_df = evidence if evidence is not None else evidence_mod.load_evidence(evidence_path)

    computation = compute_beliefs(evidence_df, reviews_df)
    report = validate_beliefs(computation.beliefs, computation.events, computation.seasonality)
    if not report.ok and strict:
        raise BeliefsIntegrityError(report)

    written_beliefs_path: Optional[Path] = None
    written_events_path: Optional[Path] = None
    written_seasonality_path: Optional[Path] = None
    if write:
        written_beliefs_path = write_beliefs_parquet(computation.beliefs, beliefs_out)
        written_events_path = write_events_parquet(computation.events, events_out)
        written_seasonality_path = write_seasonality_parquet(computation.seasonality, seasonality_out)

    return BeliefsBuildResult(
        beliefs=computation.beliefs,
        events=computation.events,
        seasonality=computation.seasonality,
        report=report,
        beliefs_path=written_beliefs_path,
        events_path=written_events_path,
        seasonality_path=written_seasonality_path,
    )
