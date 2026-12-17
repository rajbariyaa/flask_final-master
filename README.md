# D-Fliers Flight Delay Predictor

A Flask web app that predicts the arrival delay (in minutes) of a US domestic flight from its route, airline, date and scheduled times, using a pre-trained XGBoost regressor and Visual Crossing weather forecasts, plus delay heatmaps, an analytics dashboard and LSTM-based long-range delay forecasting scripts.

> This is the **second** iteration of the D-Fliers web app. The earliest version is
> [`flask_final`](https://github.com/rajbariyaa/flask_final); the later version with live flight tracking is
> [`flask_online`](https://github.com/rajbariyaa/flask_online). Compared with `flask_final`, this version moves the weather API key into a `.env` file, adds a "Visuals" menu (departure/arrival delay heatmaps and a charts page), replaces the plain airport/airline inputs with searchable pickers, and adds the PyTorch LSTM forecasting scripts and their outputs.

## Overview

D-Fliers is a student-led research team project (see `templates/about.html`) that applies machine learning to weather-related flight delays. The About page lists the data sources used: BTS flight data, Visual Crossing weather data (historical and forecast), and an airports dataset from Kaggle; the models used are an XGBoost regressor and an LSTM, with SHAP for explainability.

This repository contains:

- The Flask app (`app.py`): home/about/contact pages, a prediction dashboard, the `/predict` handler, three visualization pages and two JSON endpoints.
- The serialized XGBoost model (`models/test02.pkl`) and the airport lookup table (`airports.csv`).
- Two standalone PyTorch scripts that train an LSTM on aggregated arrival delays and forecast a year ahead (`lstm.py`, `lstm_01.py`), the saved LSTM weights (`templates/best_model.pth`), a static forecast image (`static/images/lstm_chart.png`) and a Plotly export (`arrival_delay_forecast.html`).
- A Streamlit prototype (`charts1.py`) that trains an XGBoost model on a local CSV and generates the Plotly analytics dashboard embedded in `templates/charts.html`.
- A browser-only TensorFlow.js LSTM demo page (`aaa.html`).

## Features

- Arrival-delay prediction from origin, destination, airline, date and scheduled times via `POST /predict`.
- Searchable origin/destination pickers fed by `/api/airports` (search by code, airport name or city) and a searchable airline picker, with client-side validation before submit.
- Weather forecast lookup for both airports for today/future dates, weather-risk factors (wind, visibility, precipitation, snow, extreme temperatures, severe conditions) and an overall LOW/MEDIUM/HIGH risk.
- Plotly gauge of the predicted delay on the results page.
- **Visuals** menu: departure and arrival delay heatmaps of US airports (Leaflet/Folium) and a Plotly analytics dashboard with an LSTM forecast image.
- `/health` endpoint for monitoring and `/api/airports` JSON endpoint.
- Configuration via `.env` (`python-dotenv`).

## Project structure

```text
flask_final-master/
├── app.py                        # Flask app: model loading, weather lookup, feature prep, routes
├── run.py                        # Alternate entrypoint (0.0.0.0:5000) - does not load the model, see below
├── config.py                     # Empty placeholder (0 bytes)
├── docker-compose.yml            # flask-app + optional nginx services (Dockerfile/nginx.conf not included)
├── requirements.txt              # Unpinned dependencies for the Flask app
├── .gitignore                    # Ignores .env
├── airports.csv                  # 322 US airports with IATA code, name, city, state, lat/lon
├── lstm.py                       # PyTorch bidirectional LSTM on weekly mean arrival delay, 52-week forecast
├── lstm_01.py                    # PyTorch LSTM on daily mean arrival delay, 365-day Plotly forecast
├── charts1.py                    # Streamlit prototype: trains XGBoost on full_data.csv, writes Plotly dashboard HTML
├── aaa.html                      # Standalone in-browser TensorFlow.js LSTM demo (not served by Flask)
├── arrival_delay_forecast.html   # 4.7 MB Plotly export written by lstm_01.py (not served by Flask)
├── models/
│   ├── test02.pkl                # Pickled dict: XGBRegressor + LabelEncoders + feature columns
│   └── flask final.code-workspace
├── static/
│   ├── css/main.css
│   └── images/                   # Site images, team photos, lstm_chart.png
└── templates/
    ├── base.html                 # Layout and nav: Home / About / Dashboard / Visuals (dropdown) / Contact
    ├── index.html, about.html, contact.html
    ├── dashboard.html            # Prediction form with searchable airport/airline pickers
    ├── results.html              # Prediction, gauge, weather analysis and forecast
    ├── departure_delays.html     # Folium/Leaflet heatmap (standalone page)
    ├── arrival_delays.html       # Folium/Leaflet heatmap (standalone page)
    ├── charts.html               # Generated Plotly analytics dashboard + LSTM forecast image
    └── best_model.pth            # PyTorch state_dict saved by lstm.py (not loaded by the app)
```

## Requirements

`requirements.txt` (unpinned): `Flask, gunicorn, numpy, pandas, plotly, scikit-learn, requests, shap, matplotlib, xgboost, seaborn`.

Additional packages needed that are **not** listed:

| Package | Needed by |
| --- | --- |
| `python-dotenv` | `app.py` (imported at startup; the app will not start without it) |
| `torch` | `lstm.py`, `lstm_01.py` |
| `streamlit` | `charts1.py` |

The `.idea/` config targets Python 3.13. The encoders in `models/test02.pkl` were pickled with scikit-learn 1.5.1.

## Getting started

### Installation

```bash
git clone https://github.com/rajbariyaa/flask_final-master.git
cd flask_final-master
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt python-dotenv
```

### Configuration

`app.py` calls `load_dotenv()` at import time, so a `.env` file in the repository root is read automatically (`.env` is git-ignored).

| Variable | Read by | Meaning | Default |
| --- | --- | --- | --- |
| `API_KEY` | `app.py` (`predict()`, `os.getenv('API_KEY')`) | Visual Crossing Weather API key. If unset, no weather is fetched and the results page omits the weather sections. | none |

```dotenv
API_KEY=your-visual-crossing-key
```

`app.secret_key` is a hard-coded placeholder string in `app.py` (line 18); change it for any non-local deployment. `config.py` is empty and is not imported anywhere. `docker-compose.yml` sets `FLASK_ENV`, `SECRET_KEY` and `WEATHER_API_KEY`, but the app reads `API_KEY`, not `WEATHER_API_KEY`, and does not read `SECRET_KEY`.

### Running locally

```bash
python app.py
# Model loaded successfully: 2025-07-10 20:57:07, Version: 2.0
# Airports loaded: 322 airports
```

`app.py`'s `__main__` block calls `initialize_app()` (loads `models/test02.pkl` and `airports.csv`) and serves on <http://127.0.0.1:5000> in debug mode. Run it from the repository root; the model and CSV are opened with relative paths.

`run.py` binds to `0.0.0.0:5000` but only does `from app import app; app.run(...)`; it never calls `initialize_app()`, so the model stays unloaded, `/health` returns 500 and `/predict` fails. Use `python app.py`, or call `initialize_app()` yourself before `app.run()`.

### Running with Docker Compose

`docker-compose.yml` declares a `flask-app` service (`build: .`, port `5000:5000`, mounts `./models`, `./streamlit`, `./static`, health check on `/health`) and an `nginx` service (`nginx:alpine`, port 80, mounts `./nginx.conf`). No `Dockerfile`, `nginx.conf` or `streamlit/` directory is included, so you must add a Dockerfile (install `requirements.txt` + `python-dotenv`, run `python app.py` or gunicorn) and either an nginx config or remove that service before `docker compose up` works.

## Usage

### Routes

| Method | Path | Template / response | Purpose |
| --- | --- | --- | --- |
| GET | `/` | `index.html` | Landing page |
| GET | `/about` | `about.html` | Mission, technical summary, team, references |
| GET | `/contact` | `contact.html` | Contact form (Formspree) and contact details |
| GET | `/dashboard` | `dashboard.html` | Prediction form; airline list passed to the template is `AA, UA, DL, WN, AS, B6, F9, NK, G4, SY` |
| POST | `/predict` | `results.html` or redirect to `/dashboard` with a flash message | Feature building, weather lookup, prediction |
| GET | `/departure_heatmap` | `departure_delays.html` | Heatmap of departure delays > 15 min by airport |
| GET | `/arrival_heatmap` | `arrival_delays.html` | Heatmap of arrival delays > 15 min by airport |
| GET | `/charts` | `charts.html` | Plotly analytics dashboard + LSTM forecast image |
| GET | `/api/airports` | JSON `[{IATA_CODE, AIRPORT, CITY, STATE}, ...]` | Powers the airport search boxes |
| GET | `/health` | JSON status | 200 when model and airports are loaded, else 500 |

### Prediction form inputs

The visible search boxes (`origin_search`, `dest_search`, `airline_search`) fill hidden inputs that are what the server reads:

| Hidden field | Value | Server-side rules |
| --- | --- | --- |
| `origin`, `dest` | 3-letter IATA codes selected from the dropdown | Upper-cased; must be exactly 3 characters, different from each other, and present in `airports.csv` |
| `airline` | Carrier code | Upper-cased |
| `flight_date` | `YYYY-MM-DD` (defaults to tomorrow) | Must parse |
| `departure_time`, `arrival_time` | `HH:MM` (defaults 14:00 / 17:00) | Converted to `HHMM` integers |

The airline search box first tries `fetch('/api/airlines')`; that route does not exist, so the page falls back to its built-in list (`AA, DL, UA, WN`). The results page labels predictions as Major (> 30 min), Significant (> 15), Minor (> 0) or On-Time/Early (<= 0).

## How it works

### Prediction flow (`app.py`)

1. `initialize_app()` unpickles `models/test02.pkl` into `model`, `encoders`, `feature_columns` and reads `airports.csv`.
2. `create_prediction_input()` builds one row with `YEAR, MONTH, DAY, SCHEDULED_DEPARTURE, SCHEDULED_ARRIVAL, ORIGIN_AIRPORT, DESTINATION_AIRPORT, AIRLINE`.
3. If the flight date is today or later and `API_KEY` is set, `get_weather_forecast()` looks up each airport's coordinates in `airports.csv` and calls `https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{lat},{lon}/{date}` (`unitGroup=metric`, `include=days`, elements `temp,humidity,pressure,windspeed,winddir,cloudcover,visibility,conditions,precip,snow`). The numeric values become the `origin_*` / `dest_*` features.
4. Missing feature columns are filled with `0`, categorical columns are label-encoded (unknown values map to each encoder's first class), the row is re-indexed to `feature_columns`, and `model.predict()` returns the delay in minutes.
5. `analyze_weather_impact()` turns the raw forecasts into delay factors with fixed thresholds (wind > 40 km/h, visibility < 5 km, precipitation > 10 mm, snow > 0.5 cm, temperature < -10 C or > 35 C, severe-condition keywords) and a LOW/MEDIUM/HIGH risk; `create_delay_visualization()` builds the Plotly gauge JSON rendered by `results.html`.

### Visuals pages

- `departure_delays.html` / `arrival_delays.html` are Folium-generated Leaflet maps (OpenStreetMap tiles, `leaflet_heat` plugin) centered on the US with a green-to-red heat gradient and a legend. The summary boxes embedded in the HTML report the statistics computed when they were generated: arrivals - 318 airports with delays > 15 min, 1,438,121 delayed of 8,079,310 flights, mean delay 66.1 min, median 39.7 min, delayed-flight rate 17.1 %, most delayed airport GFK, least ITO; departures - 318 airports, 1,442,953 of 8,079,311 flights, mean 75.5 min, median 46.9 min, rate 15.0 %, most delayed BGM, least ADK. The script that produced these maps is not in the repo.
- `charts.html` is the HTML written by `charts1.py`'s `generate_html_charts()` ("Generated on 2025-07-23 16:05:40") with the figure JSON embedded: top-10 airports by average arrival delay, monthly trend, delay-cause pie (air system, security, airline, late aircraft, weather), airline comparison, day-of-week pattern and a route-specific panel. A forecast section below it shows `static/images/lstm_chart.png` with explanatory text.

### LSTM forecasting scripts

Both scripts are standalone (not imported by the app) and expect CSVs that are not in the repository.

- **`lstm.py`** reads `total_data.csv` (`FL_DATE`, `ARR_DELAY`, `CANCELLED`, `DIVERTED`), drops cancelled/diverted flights, resamples to **weekly mean arrival delay**, scales with `MinMaxScaler`, and builds sequences of 6 weeks to predict the next week. Data are split 70/15/15 (train/val/test). The model is a 2-layer **bidirectional** LSTM (hidden size 64, dropout 0.2) with a linear head, trained full-batch with Adam (lr 0.001, weight decay 1e-5), `ReduceLROnPlateau`, MSE loss, up to 100 epochs and early stopping (patience 20). The best validation checkpoint is saved as `best_model.pth`. It then prints test RMSE/MAE/MAPE, forecasts 52 weeks recursively, plots losses, actual vs predicted, history + forecast and a 95 % interval (1.96 x residual std), and writes `weekly_flight_delay_forecast.csv`.
- **`lstm_01.py`** reads `flights_sample_3m.csv`, keeps flights up to 2023-08-31, aggregates **daily mean arrival delay**, scales to [-1, 1], uses 30-day sequences and an 80/20 split, trains a 2-layer unidirectional LSTM (hidden 128, dropout 0.3) for 100 epochs, prints test RMSE, forecasts 365 days recursively, and writes a Plotly chart (7-day smoothed history + forecast) to `arrival_delay_forecast.html`.

Neither script stores its metrics; the numbers are printed at run time only.

### Streamlit prototype (`charts1.py`)

`streamlit run charts1.py` loads `full_data.csv` (git-ignored in later versions; not included), trains an `XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1)` on every column except `DEPARTURE_DELAY`, `ARRIVAL_DELAY`, `ARRIVAL_TIME` and `FLIGHT_DATE` with an 80/20 split, takes origin/destination/airline/date/times as input, fills remaining numeric features with route-and-month averages from the CSV, summarizes historical weather for the route, and writes `flight_delay_dashboard_<timestamp>.html`. This is the generator behind `templates/charts.html`.

### `aaa.html`

A self-contained page (TensorFlow.js 4.13, Chart.js 3.9.1, PapaParse) that lets you upload a flight CSV or generate 1,000 synthetic rows, train a small LSTM in the browser, view MAE/RMSE and loss curves, and predict a delay from carrier, month, departure time and weather delay. It is an experiment and is not served by Flask.

## Data and models

- **`airports.csv`** - 322 rows, `IATA_CODE, AIRPORT, CITY, STATE, COUNTRY, LATITUDE, LONGITUDE`. Used for airport validation, weather coordinates and `/api/airports`.
- **`models/test02.pkl`** (4.8 MB) - dict with `model` (`xgboost.sklearn.XGBRegressor`, objective `reg:squarederror`), `encoders` (`LabelEncoder`s for `AIRLINE` with 20 carrier codes, `ORIGIN_AIRPORT` and `DESTINATION_AIRPORT` with 319 codes each, `origin_weather_desc` / `dest_weather_desc` with 13 condition strings each), `feature_columns` (32 columns: `YEAR, MONTH, DAY, AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT, SCHEDULED_DEPARTURE, SCHEDULED_ARRIVAL, ORIGIN_LATITUDE, ORIGIN_LONGITUDE, DEST_LATITUDE, DEST_LONGITUDE` plus ten `origin_*` and ten `dest_*` weather columns), `model_type` `XGBRegressor`, `created_date` `2025-07-10 20:57:07`, `version` `2.0`. Its training script and metrics are not in this repo.
- **`templates/best_model.pth`** (541 KB) - a PyTorch `state_dict` zip containing `lstm.weight_ih_l0 ... lstm.bias_hh_l1_reverse` and `linear.weight/bias`; the tensor shapes match `lstm.py`'s bidirectional 2-layer, hidden-64, input-size-1 model, so this is the checkpoint `lstm.py` saves. It is not loaded by the Flask app and lives in `templates/` only because that is where it was committed.
- **`static/images/lstm_chart.png`** (415 KB) - static image titled "Arrival Delay Forecast (Next 1 Year)": daily average arrival delay from 2019 through roughly August 2023 (blue) followed by a one-year forecast (red). It matches the daily aggregation and 365-day horizon of `lstm_01.py`, but no script in the repo writes this exact PNG. It is displayed on `/charts`.
- **`arrival_delay_forecast.html`** (4.7 MB) - the interactive Plotly version of the forecast written by `lstm_01.py`.

## Known limitations / notes

- `run.py` does not load the model (see Running locally).
- `python-dotenv` is required by `app.py` but missing from `requirements.txt`; `torch` and `streamlit` are needed for the scripts.
- The app never fills `ORIGIN_LATITUDE`, `ORIGIN_LONGITUDE`, `DEST_LATITUDE`, `DEST_LONGITUDE` or the `*_weather_desc` features (they are sent as `0`); for past dates all weather features are `0`.
- `SY` (Sun Country) is in the airline list but not in the `AIRLINE` encoder, so it maps to the first class (`9E`).
- The heatmap and charts pages are standalone HTML (no site navigation); `charts.html` is a generated snapshot, not computed at request time.
- `about.html` references `static/images/pic1.jpg`, `pic2.jpg` and `pic3.jpg`, which do not exist, so three team photos are broken; the "GitHub Repository" link there is a placeholder.
- `docker-compose.yml` references a `Dockerfile`, `nginx.conf` and `streamlit/` that are not in the repo, and sets `WEATHER_API_KEY` where the app expects `API_KEY`.
- No automated tests and no license file are included.
