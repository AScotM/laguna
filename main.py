#!/usr/bin/env python3
"""Laguna 3.0 — hourly water-level forecasting and hindcast evaluation."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import argparse
import json
import math
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

DEFAULT_DAYS = 14
DEFAULT_HOURS = 48
DEFAULT_AMPLITUDES = [2.0, 1.0]
DEFAULT_PERIODS = [12.42, 12.0]
DEFAULT_PHASES = [0.0, 0.0]
DEFAULT_VALIDATION_HOURS = 48
DEFAULT_OUTPUT = "laguna_forecast"

METHODS = ("harmonic", "arima", "hybrid", "persistence")


@dataclass
class ModelMetrics:
    method: str
    mae: float
    rmse: float
    bias: float
    residual_std: float
    samples: int


def parse_float_list(value):
    try:
        values = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated numeric values") from exc

    if not values or not all(math.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError("Values must be finite numbers")

    return values


def generate_tide(hours, amplitudes, periods, phases):
    hours = np.asarray(hours, dtype=float)
    values = np.zeros(len(hours), dtype=float)

    for amplitude, period, phase in zip(amplitudes, periods, phases):
        values += amplitude * np.sin(2.0 * np.pi * hours / period + phase)

    return values


def harmonic_matrix(hours, periods):
    hours = np.asarray(hours, dtype=float)

    columns = [np.ones(len(hours), dtype=float)]

    for period in periods:
        angle = 2.0 * np.pi * hours / period
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))

    return np.column_stack(columns)


def harmonic_forecast(observed, horizon, periods):
    count = len(observed)

    training_hours = np.arange(count)
    future_hours = np.arange(count, count + horizon)

    design = harmonic_matrix(training_hours, periods)

    coefficients, _, _, _ = np.linalg.lstsq(design, observed, rcond=None)

    fitted = design @ coefficients

    future_design = harmonic_matrix(future_hours, periods)

    predicted = future_design @ coefficients

    return predicted, observed - fitted


def arima_forecast(observed, horizon):
    observed = np.asarray(observed, dtype=float)

    mean = float(np.mean(observed))
    scale = float(np.std(observed))

    if scale <= 1e-12:
        raise ValueError("ARIMA requires nonconstant observations")

    scaled = (observed - mean) / scale

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)

        model = ARIMA(
            scaled, order=(2, 0, 2), enforce_stationarity=True, enforce_invertibility=True
        )

        fitted = model.fit()

    convergence_warnings = [
        warning for warning in captured if issubclass(warning.category, ConvergenceWarning)
    ]

    if convergence_warnings:
        raise RuntimeError("ARIMA optimization did not converge")

    if not fitted.mle_retvals.get("converged", True):
        raise RuntimeError("ARIMA optimization did not converge")

    forecast = np.asarray(fitted.forecast(steps=horizon), dtype=float)

    predicted = forecast * scale + mean

    residuals = np.asarray(fitted.resid, dtype=float) * scale

    return predicted, residuals


def hybrid_forecast(observed, horizon, periods):
    harmonic_values, harmonic_residuals = harmonic_forecast(observed, horizon, periods)

    if np.std(harmonic_residuals) <= 1e-10:
        return harmonic_values, harmonic_residuals

    residual_forecast, residual_errors = arima_forecast(harmonic_residuals, horizon)

    return harmonic_values + residual_forecast, residual_errors


def forecast_method(method, observed, horizon, periods):
    if method == "persistence":
        return np.full(horizon, observed[-1]), np.diff(observed)
    if method == "harmonic":
        return harmonic_forecast(observed, horizon, periods)

    if method == "arima":
        return arima_forecast(observed, horizon)

    if method == "hybrid":
        return hybrid_forecast(observed, horizon, periods)

    raise ValueError(f"Unknown forecasting method: {method}")


def calculate_metrics(method, actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths differ")

    if not np.all(np.isfinite(predicted)):
        raise ValueError("Forecast contains nonfinite values")

    errors = actual - predicted

    return ModelMetrics(
        method=method,
        mae=float(np.mean(np.abs(errors))),
        rmse=float(np.sqrt(np.mean(errors**2))),
        bias=float(np.mean(errors)),
        residual_std=float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        samples=len(errors),
    )


VERSION = "3.0.0"
LT = "https://api.meteo.lt/v1/hydro-stations"
NOAA = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NOAA_LIST = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels"
CREDIT = "Lithuanian Hydrometeorological Service (LHMT), https://api.meteo.lt/ — CC BY-SA 4.0"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--source", choices=["meteo", "noaa", "csv", "synthetic"])
    parser.add_argument("--station", help="LHMT station code or NOAA station number")
    parser.add_argument("--stations", action="store_true", help="list stations for the chosen API")
    parser.add_argument("--input", type=Path, help="hourly CSV, implies --source csv")
    parser.add_argument("--end", help="last observation, ISO UTC hour, e.g. 2026-12-17T23:00Z")
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="reserve final --hours of CSV for independent scoring",
    )
    parser.add_argument("--datum", default="MLLW", help="NOAA reference datum")
    parser.add_argument(
        "--product", choices=["water_level", "hourly_height"], default="water_level"
    )
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--hours", type=int, default=DEFAULT_HOURS)
    parser.add_argument("--validation-hours", type=int, default=DEFAULT_VALIDATION_HOURS)
    parser.add_argument("--folds", type=int, default=3, help="rolling validation windows")
    parser.add_argument(
        "--max-gap", type=int, default=2, help="max consecutive missing training hours"
    )
    parser.add_argument("--method", choices=("auto",) + METHODS, default="auto")
    parser.add_argument("--periods", type=parse_float_list, default=DEFAULT_PERIODS)
    parser.add_argument("--amplitudes", type=parse_float_list, default=DEFAULT_AMPLITUDES)
    parser.add_argument("--phases", type=parse_float_list, default=DEFAULT_PHASES)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "laguna")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="use only previously cached API responses"
    )
    mode.add_argument("--refresh", action="store_true", help="bypass the cache")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="CSV file prefix")
    parser.add_argument("--chart", action="store_true", help="draw an ASCII forecast")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    args.source = args.source or ("csv" if args.input else "meteo")
    if (args.source == "csv") != bool(args.input):
        parser.error("--input requires CSV mode and vice versa")
    if args.backtest and (not args.input or args.end):
        parser.error("--backtest requires --input and chooses its own cutoff")
    if args.stations and args.source not in ("meteo", "noaa"):
        parser.error("--stations requires an API source")
    if (
        args.source == "noaa"
        and args.product == "hourly_height"
        and not args.end
        and not args.stations
    ):
        parser.error("specify --end for archived NOAA hourly heights")
    if args.station is None:
        args.station = {"meteo": "juodkrantes-vms", "noaa": "8518750"}.get(args.source, args.source)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.station):
        parser.error("invalid station code")
    if not 1 <= args.days <= 365 or not 1 <= args.hours <= 720 or not 1 <= args.folds <= 20:
        parser.error("days must be 1–365, hours 1–720 and folds 1–20")
    if args.source in ("meteo", "noaa") and args.days > 29:
        parser.error("use up to 29 days per API run")
    if args.validation_hours < 1 or args.days * 24 - args.folds * args.validation_hours < 48:
        parser.error("leave 48 training hours before the first validation fold")
    if args.max_gap < 0 or min(args.periods) <= 0 or len(set(args.periods)) != len(args.periods):
        parser.error("use a nonnegative gap and distinct positive periods")
    if args.source == "synthetic" and not len(args.periods) == len(args.amplitudes) == len(
        args.phases
    ):
        parser.error("synthetic periods, amplitudes and phases must be equal in count")
    return args


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8", newline=""
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Cache:
    """Store each successful JSON response separately. Never silently substitute data."""

    def __init__(self, args):
        self.args = args

    def get(self, url, ttl=1800):
        name = hashlib.sha256(url.encode()).hexdigest() + ".json"
        path = self.args.cache_dir / name
        if path.exists() and not self.args.refresh:
            if self.args.offline or time.time() - path.stat().st_mtime < ttl:
                return json.loads(path.read_text(encoding="utf-8"))
        if self.args.offline:
            raise ValueError(f"No cached response for {url}")
        request = Request(url, headers={"User-Agent": "Laguna/3.0"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=20) as response:
                    data = json.load(response)
                break
            except (URLError, TimeoutError) as error:
                if (
                    attempt == 2
                    or isinstance(error, HTTPError)
                    and error.code < 500
                    and error.code != 429
                ):
                    raise
                time.sleep(2**attempt)
        if isinstance(data, dict) and "error" in data:
            raise ValueError(str(data["error"]))
        atomic_text(path, json.dumps(data, ensure_ascii=False))
        return data


def stations(args, cache):
    if args.source == "meteo":
        return [
            {"code": s["code"], "name": s["name"], "water_body": s.get("waterBody")}
            for s in cache.get(LT, 86400)
        ]
    return [{"code": s["id"], "name": s["name"]} for s in cache.get(NOAA_LIST, 86400)["stations"]]


def hour(value):
    stamp = pd.to_datetime(value, utc=True)
    if pd.isna(stamp) or stamp != stamp.floor("h"):
        raise ValueError(f"Expected a whole UTC hour: {value}")
    return stamp


def series(times, values, scale=1.0):
    index = pd.to_datetime(list(times), utc=True)
    if index.hasnans or index.has_duplicates or not index.equals(index.floor("h")):
        raise ValueError("Timestamps must be unique whole UTC hours")
    data = pd.Series(pd.to_numeric(list(values), errors="raise"), index=index, dtype=float) * scale
    if data.dropna().empty or np.isinf(data).any():
        raise ValueError("No usable measurements or infinite value")
    return data.sort_index()


def meteo_data(args, cache, end):
    station_url = f"{LT}/{args.station}/observations/measured"
    latest = None
    if end is None:
        latest = cache.get(station_url + "/latest", 900)
        available = [
            hour(r["observationTimeUtc"])
            for r in latest["observations"]
            if r.get("waterLevel") is not None
        ]
        if not available:
            raise ValueError("Station has no recent water-level measurements")
        end = max(available)
    start = end - pd.Timedelta(hours=args.days * 24 - 1)
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")

    def get_day(day):
        if latest and day == end.normalize():
            return latest
        return cache.get(f"{station_url}/{day.date()}", 86400 if day < end.normalize() else 900)

    # Limit concurrent requests. The final 'latest' response overlaps yesterday.
    rows = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for response in pool.map(get_day, dates):
            station = response["station"]
            if station["code"] != args.station:
                raise ValueError("Station mismatch")
            for row in response["observations"]:
                rows[row["observationTimeUtc"]] = row.get("waterLevel")
    return (
        series(rows.keys(), rows.values(), 0.01),
        end,
        {
            "name": station["name"],
            "water_body": station.get("waterBody"),
            "datum": "station gauge",
            "attribution": CREDIT,
            "url": station_url,
        },
    )


def noaa_data(args, cache, end):
    last = end if end is not None else pd.Timestamp.now(tz="UTC").floor("h")
    start = last - pd.Timedelta(days=args.days)
    params = dict(
        product=args.product,
        application="laguna",
        begin_date=start.strftime("%Y%m%d"),
        end_date=last.strftime("%Y%m%d"),
        datum=args.datum,
        station=args.station,
        time_zone="gmt",
        units="metric",
        format="json",
    )
    url = NOAA + "?" + urlencode(params)
    response = cache.get(url)
    station = response["metadata"]
    if str(station["id"]) != args.station:
        raise ValueError("Station mismatch")
    rows = [row for row in response["data"] if row["t"].endswith(":00")]
    values = series([r["t"] for r in rows], [r["v"] or None for r in rows])
    return (
        values,
        end,
        {
            "name": station["name"],
            "attribution": "NOAA CO-OPS",
            "datum": args.datum,
            "product": args.product,
            "url": url,
        },
    )


def csv_data(path):
    frame = pd.read_csv(path)
    columns = [name for name in ("water_level_m", "water_level_cm") if name in frame]
    if "timestamp_utc" not in frame or len(columns) != 1:
        raise ValueError("CSV requires timestamp_utc and water_level_m or water_level_cm")
    for field in ("station", "attribution", "datum"):
        if field in frame and frame[field].nunique() > 1:
            raise ValueError(f"Mixed {field} in CSV")
    meta = {
        k: str(frame[k].iloc[0])
        for k in ("station", "attribution", "datum")
        if k in frame and len(frame)
    }
    return (
        series(frame.timestamp_utc, frame[columns[0]], 0.01 if columns[0].endswith("_cm") else 1),
        meta,
    )


def observations(args, cache):
    end = hour(args.end) if args.end else None
    held_out = None
    size = args.days * 24
    if args.source == "meteo":
        data, end, meta = meteo_data(args, cache, end)
    elif args.source == "noaa":
        data, end, meta = noaa_data(args, cache, end)
    elif args.source == "csv":
        data, meta = csv_data(args.input)
        if args.backtest:
            end = data.index[-1] - pd.Timedelta(hours=args.hours)
            held_out = data.reindex(
                pd.date_range(start=end + pd.Timedelta(hours=1), periods=args.hours, freq="h")
            )
            if held_out.isna().any():
                raise ValueError("Backtest requires complete hourly observations in the holdout")
    else:
        end = end if end is not None else pd.Timestamp.now(tz="UTC").floor("h")
        times = pd.date_range(end=end, periods=size, freq="h")
        data = pd.Series(
            generate_tide(np.arange(size), args.amplitudes, args.periods, args.phases), index=times
        )
        meta = {"name": "Synthetic tide", "attribution": "Simulation"}
    if end is None:
        end = data.last_valid_index()
    index = pd.date_range(end=end, periods=size, freq="h")
    values = data.reindex(index)
    if pd.isna(values.iloc[-1]) or pd.isna(values.iloc[0]):
        raise ValueError(
            f"Missing endpoint in {index[0]} to {end}. Check dates, station and available history."
        )
    return values, {"source": args.source, "station": args.station, "units": "m", **meta}, held_out


def training_values(data, max_gap):
    """Fill small internal gaps using only data before the forecast origin."""
    if data.isna().any():
        if max_gap == 0:
            raise ValueError("Missing measurements with interpolation disabled")
        data = data.interpolate(limit=max_gap, limit_area="inside")
    if data.isna().any():
        raise ValueError("Training window has an endpoint gap or a gap longer than --max-gap")
    return data.to_numpy(dtype=float)


def predict(method, history, horizon, periods):
    values, _ = forecast_method(method, history, horizon, periods)
    if values.shape != (horizon,) or not np.isfinite(values).all():
        raise ValueError("Invalid model result")
    return values


MODEL_ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def validate(data, args):
    """Expanding training window. Each test block is scored once per model."""
    blocks = []
    width = args.validation_hours
    for fold in range(args.folds):
        start = len(data) - (args.folds - fold) * width
        train = training_values(data.iloc[:start], args.max_gap)
        test = data.iloc[start : start + width].dropna()
        if test.empty:
            raise ValueError("Validation block has no observations")
        offsets = data.index[start : start + width].get_indexer(test.index)
        blocks.append((train, test, offsets))

    failures = {}
    scores = []
    validation = []
    for method in METHODS:
        rows = []
        for number, (train, test, offsets) in enumerate(blocks, 1):
            try:
                predictions = predict(method, train, width, args.periods)
            except MODEL_ERRORS as error:
                failures[method] = f"Validation fold {number}: {error}"
                break
            for stamp, value, offset in zip(test.index, test, offsets):
                rows.append(
                    dict(
                        method=method,
                        fold=number,
                        timestamp_utc=stamp.isoformat(),
                        lead_hour=int(offset) + 1,
                        actual_m=value,
                        forecast_m=float(predictions[offset]),
                    )
                )
        if method not in failures:
            scores.append(
                calculate_metrics(
                    method, [r["actual_m"] for r in rows], [r["forecast_m"] for r in rows]
                )
            )
            validation.extend(rows)
    scores.sort(key=lambda score: (score.rmse, score.mae))
    return scores, validation, failures


def forecast(data, args):
    history = training_values(data, args.max_gap)
    scores, validation, failures = validate(data, args)
    candidates = [score.method for score in scores]
    if args.method != "auto":
        if args.method not in candidates:
            raise ValueError(f"{args.method}: {failures.get(args.method,'unavailable')}")
        candidates = [args.method]

    # Refit on all observations. A successful validation does not guarantee
    # that the optimizer converges on the longer series.
    for method in candidates:
        try:
            values = predict(method, history, args.hours, args.periods)
            break
        except MODEL_ERRORS as error:
            failures[method] = f"Final fit: {error}"
    else:
        raise RuntimeError(f"No usable final model: {failures}")

    errors = [abs(r["actual_m"] - r["forecast_m"]) for r in validation if r["method"] == method]
    radius = float(np.quantile(errors, 0.95, method="higher"))
    future = pd.date_range(
        start=data.index[-1] + pd.Timedelta(hours=1), periods=args.hours, freq="h"
    )
    rows = []
    for lead, (stamp, value) in enumerate(zip(future, values), 1):
        # Do not extrapolate uncertainty beyond the validation horizon.
        measured = lead <= args.validation_hours
        rows.append(
            dict(
                timestamp_utc=stamp.isoformat(),
                method=method,
                forecast_m=float(value),
                lower_m=float(value - radius) if measured else None,
                upper_m=float(value + radius) if measured else None,
            )
        )
    return (
        dict(
            selected_method=method,
            metrics=[asdict(s) for s in scores],
            failures=failures,
            validation_abs_error_p95_m=radius,
            forecast=rows,
        ),
        validation,
    )


def score_holdout(results, held_out):
    """Use withheld measurements only after model selection and final fitting."""
    predictions = []
    for row, (stamp, actual) in zip(results["forecast"], held_out.items(), strict=True):
        if pd.Timestamp(row["timestamp_utc"]) != stamp:
            raise ValueError("Forecast and holdout timestamps do not match")
        row["actual_m"] = float(actual)
        row["error_m"] = float(actual) - row["forecast_m"]
        predictions.append(row["forecast_m"])
    results["holdout_metrics"] = asdict(
        calculate_metrics(results["selected_method"], held_out, predictions)
    )


def export(args, data, report, validation):
    meta = report["metadata"]
    observed = [dict(timestamp_utc=t.isoformat(), water_level_m=v) for t, v in data.items()]
    tables = {
        "": report["forecast"],
        "_metrics": report["metrics"],
        "_validation": validation,
        "_observations": observed,
    }
    targets = {name: Path(f"{args.output}{name}.csv") for name in tables}
    for path in targets.values():
        if path.is_symlink() or path.is_dir():
            raise ValueError(f"Invalid output destination: {path}")
        if args.input and (
            path.resolve() == args.input.resolve() or path.exists() and path.samefile(args.input)
        ):
            raise ValueError(f"Output would overwrite input: {path}")
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        for key in ("station", "datum", "attribution"):
            if key in meta:
                frame[key] = meta[key]
        atomic_text(targets[name], frame.to_csv(index=False))


def chart(rows):
    values = [row["forecast_m"] for row in rows]
    low, high = min(values), max(values)
    print("\nForecast range in metres (UTC)")
    for row in rows[:: max(1, math.ceil(len(rows) / 24))]:
        value = row["forecast_m"]
        length = round(36 * (value - low) / (high - low)) if high > low else 0
        print(f"{row['timestamp_utc'][:16]}  {value:8.3f}  {'#'*length}*")


def show(report, args):
    meta = report["metadata"]
    print(f"Laguna {VERSION}   {meta.get('name',meta['station'])}   {meta.get('datum','metres')}")
    print(meta.get("attribution", "Local observations"))
    print(f"Last observation  {report['last_observation_utc']}   {report['last_level_m']:.3f} m")
    print(f"Interpolated hours  {report['interpolated_hours']}   Validation folds  {args.folds}")
    print("\nModel             MAE (m)    RMSE (m)    Bias (m)    Samples")
    for row in report["metrics"]:
        print(
            f"{row['method']:<15}{row['mae']:10.4f}{row['rmse']:12.4f}{row['bias']:12.4f}{row['samples']:11}"
        )
    for method, error in report["failures"].items():
        print(f"{method} unavailable — {error}")
    print(f"\nSelected model  {report['selected_method']}")
    if "holdout_metrics" in report:
        score = report["holdout_metrics"]
        print(
            f"Independent holdout   MAE {score['mae']*100:.2f} cm   RMSE {score['rmse']*100:.2f} cm"
        )
    if args.chart:
        chart(report["forecast"])
    else:
        print("UTC hour              Forecast (m)   Empirical range (m)")
        for row in report["forecast"]:
            band = (
                "n/a" if row["lower_m"] is None else f"{row['lower_m']:.3f} to {row['upper_m']:.3f}"
            )
            print(f"{row['timestamp_utc'][:16]}      {row['forecast_m']:10.3f}   {band}")
    print(f"\nCSV prefix  {args.output}")
    print("Experimental water-level estimates. Do not use for navigation or flood warnings.")


def run(args):
    cache = Cache(args)
    if args.stations:
        entries = stations(args, cache)
        credit = CREDIT if args.source == "meteo" else "NOAA CO-OPS"
        if args.json:
            print(
                json.dumps(
                    {"attribution": credit, "stations": entries}, ensure_ascii=False, indent=2
                )
            )
        else:
            print(credit)
            for item in entries:
                print(f"{item['code']:<32} {item['name']}  {item.get('water_body','')}")
        return
    data, meta, held_out = observations(args, cache)
    results, validation = forecast(data, args)
    if held_out is not None:
        score_holdout(results, held_out)
    report = dict(
        tool="Laguna",
        version=VERSION,
        metadata=meta,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        first_observation_utc=data.index[0].isoformat(),
        last_observation_utc=data.index[-1].isoformat(),
        last_level_m=float(data.iloc[-1]),
        interpolated_hours=int(data.isna().sum()),
        observation_days=args.days,
        forecast_hours=args.hours,
        validation_hours=args.validation_hours,
        folds=args.folds,
        experimental=True,
        **results,
    )
    export(args, data, report, validation)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    elif not args.quiet:
        show(report, args)


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
        return 0
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        TypeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"Laguna: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
