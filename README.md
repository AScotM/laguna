# Laguna 3.0.0

Laguna forecasts hourly water levels in a Linux terminal. Running it with
no options retrieves measured water levels for Juodkrantė on the Curonian
Lagoon. The default forecast covers 48 hours after the last observation.
All times are UTC. All calculations use metres relative to the source gauge.

**Experimental use only.** Do not use these estimates for navigation, flood
warnings or other safety decisions. The models have no wind, surge, rainfall
or river flow inputs. Different stations may use different vertical references.

## Install and try it

Use Python 3.11 or newer. From the project directory, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 main.py --chart
```

The first online run downloads daily observations. You can try the included
data immediately without contacting an API after installing dependencies.

```bash
python3 main.py --input examples/juodkrante.csv --backtest --method harmonic --chart
```

## Lithuanian water levels

```bash
python3 main.py --stations
python3 main.py --station juodkrantes-vms --days 14 --hours 48
python3 main.py --station klaipedos-juru-uosto-vms --output port
python3 main.py --station palangos-vms --chart --output palanga
```

| Station | Water body | Measured observations |
| --- | --- | --- |
| Juodkrantė | Curonian Lagoon | [Latest 24 hours](https://api.meteo.lt/v1/hydro-stations/juodkrantes-vms/observations/measured/latest) |
| Klaipėda port | Baltic Sea | [Latest 24 hours](https://api.meteo.lt/v1/hydro-stations/klaipedos-juru-uosto-vms/observations/measured/latest) |
| Palanga | Baltic Sea | [Latest 24 hours](https://api.meteo.lt/v1/hydro-stations/palangos-vms/observations/measured/latest) |

The [Meteo LT API](https://api.meteo.lt/) provides recent measured observations
by UTC date over a rolling 30-day window. Laguna converts waterLevel from
centimetres to metres. A value of 524.4 cm becomes 5.244 m on that station's
gauge. It does not imply 5.244 m above mean sea level. The station directory
also contains inland stations. Some stations may lack usable water levels.

## NOAA CO-OPS

```bash
python3 main.py --source noaa --stations
python3 main.py --source noaa --station 8518750 --chart --output battery
python3 main.py --source noaa --station 8518750 --product hourly_height \
  --end 2025-01-16T23:00Z --datum MLLW --output archive
```

Station 8518750 is The Battery, New York. The default water_level product
contains preliminary or verified six-minute measurements. Laguna takes the
reading at minute 00. It does not average the six-minute values. Use the
verified hourly_height product with an explicit historical end time.
Select a datum supported by the station. MLLW is the default.
See [NOAA CO-OPS](https://api.tidesandcurrents.noaa.gov/api/prod/).
Neither integration needs a key.

## Local data and cache

API runs allow 1–29 observation days, subject to the training minimum
and provider availability. Laguna caches successful JSON responses under
~/.cache/laguna. Use --cache-dir to change this path, --refresh to bypass
cached entries or --offline to prohibit requests. Offline mode can reuse
expired data. Check the last observation time. For reproducible runs keep
the observations CSV, since the latest request and NOAA dates change over time.

```bash
python3 main.py --input lagoon.csv --output replay --json > replay.json
python3 main.py --source synthetic --periods 12.42,12 --amplitudes 2,1 --phases 0,0
```

CSV input requires timestamp_utc and exactly one of water_level_m or
water_level_cm. Optional station, datum and attribution columns are preserved.
Use one station per file. Supply one reading per whole UTC hour. Naive times
are interpreted as UTC. Duplicate timestamps are rejected. A short example
of the format follows. Actual runs require enough rows for the chosen windows.

```csv
timestamp_utc,water_level_cm
2026-12-04T00:00:00Z,495.5
2026-12-04T01:00:00Z,496.1
```

By default, gaps of up to two hours inside a training window are linearly
interpolated. --max-gap 0 disables interpolation. Missing endpoints, longer
gaps and missing holdout readings stop the run. Validation scores omit
unmeasured targets. Interpolation is repeated separately for each training
window to prevent information crossing its cutoff.

## Models and interpretation

- **Harmonic** fits a constant and sine/cosine terms by least squares.
  The default periods are 12.42 and 12 hours. They are assumptions, not
  station-specific estimates.
- **ARIMA** fits a standardized ARIMA(2,0,2) series.
- **Hybrid** adds an ARIMA forecast of harmonic residuals.
- **Persistence** repeats the final observed level as a simple benchmark.

With --method auto, Laguna uses three consecutive 48-hour validation blocks.
Each fit uses only earlier data. The training history expands after each
block. A model must complete every fold. Pooled RMSE ranks the models and
MAE breaks ties. If final fitting fails, Laguna tries the next ranked model
and records the failure. An explicit --method requires that model to succeed.

Adjust --folds and --validation-hours so that at least 48 hours remain for
the first training window. --days counts all training and validation hours.
Use --hours to set the forecast length. --end fixes the last observation.

The displayed range is the forecast plus or minus the empirical 95th
percentile of absolute validation errors pooled across leads. This is a
descriptive error band with no guarantee of 95% coverage. Beyond the
validation horizon, the band is left blank. Bias is actual minus forecast.

## Reproduce the Juodkrantė experiment

The included CSV contains 384 continuous hourly readings from 4–19 December
2026 UTC. --backtest reserves the last 48 hours for independent scoring.
Only the preceding 336 readings are used for model selection and fitting.

```bash
python3 main.py --input examples/juodkrante.csv --backtest --folds 1 --method harmonic --output harmonic
python3 main.py --input examples/juodkrante.csv --backtest --folds 1 --method persistence --output persistence
python3 main.py --input examples/juodkrante.csv --backtest --folds 1 --output automatic
```

| Model | Validation RMSE | Holdout MAE | Holdout RMSE |
| --- | ---: | ---: | ---: |
| Harmonic | 3.61 cm | 3.07 cm | 3.41 cm |
| Persistence | 3.28 cm | 6.19 cm | 6.42 cm |

Persistence won that validation window. Harmonic did better on December
18–19. The original review also observed an ARIMA refit failure and a hybrid
validation failure. Optimizer behavior can vary with software versions and
numerical scaling. This single comparison does not establish a general winner.

## Files and maintenance

The default prefix is laguna_forecast. Use --output to choose a separate
prefix for each experiment. Existing output files are replaced individually.

| Suffix | Contents |
| --- | --- |
| .csv | Hourly forecast and empirical band, plus actuals and errors in backtest mode |
| _metrics.csv | Model validation scores in metres and sample counts |
| _validation.csv | Per-fold observations, predictions and lead hours |
| _observations.csv | Original hourly input grid in metres before gap filling |

--json prints a machine-readable report including model failures and
holdout scores. --quiet suppresses the text report. Both still write CSVs.
--chart displays up to 24 sampled forecast rows scaled to the forecast range.
Exit codes are 0 for success, 1 for runtime errors, 2 for invalid arguments
and 130 for interruption.

All application code is in main.py. The main entry points are observations,
validate, forecast and export. The tests in test_main.py run offline.
Tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and statsmodels 0.15.0.

## Attribution and licensing

The application retains its GNU GPL v3 license. See LICENSE.

Data source for examples/juodkrante.csv and the Lithuanian case study is the
Lithuanian Hydrometeorological Service under the Ministry of Environment
(LHMT, Lietuvos hidrometeorologijos tarnyba prie Aplinkos ministerijos).
[Juodkrantė measured observations](https://api.meteo.lt/v1/hydro-stations/juodkrantes-vms/observations/measured)
were retrieved on 20 December 2026. Daily JSON responses were combined,
water-level and UTC fields selected and attribution added. Values remain in
centimetres. The included observations and derived data table are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Retain attribution and follow the applicable data terms when redistributing.
