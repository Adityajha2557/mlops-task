# MLOps Rolling Mean Signal Pipeline

A minimal, reproducible batch job that computes a binary trading signal from OHLCV close prices using a configurable rolling mean.

---

## Repository Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Pipeline configuration
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Docker build spec
├── metrics.json     # Sample output (successful run)
├── run.log          # Sample log (successful run)
└── README.md
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker Build & Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml`
- Runs the pipeline
- Prints `metrics.json` to stdout
- Exits `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

| Key      | Type   | Description                        |
|----------|--------|------------------------------------|
| `seed`   | int    | NumPy random seed (reproducibility)|
| `window` | int    | Rolling mean window size           |
| `version`| string | Pipeline version tag               |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Pipeline Logic

1. **Load + validate config** — checks required fields (`seed`, `window`, `version`)
2. **Set seed** — `numpy.random.seed(seed)` for determinism
3. **Load + validate dataset** — checks file exists, non-empty, has `close` column
4. **Rolling mean** — `close.rolling(window=window, min_periods=window).mean()`
   - First `window-1` rows produce NaN and are **excluded** from signal computation
5. **Signal** — `signal = 1 if close > rolling_mean else 0`
6. **Metrics** — `rows_processed`, `signal_rate`, `latency_ms` written to JSON

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 45,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (not 10000) because the first 4 rows are warm-up NaNs excluded from signal computation with `window=5`.

---

## Error Output

Any failure writes and prints:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

and exits with a non-zero code.
