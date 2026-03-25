#!/usr/bin/env python3
"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Computes a binary trading signal from OHLCV close prices.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    try:
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Metrics written to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write metrics: {e}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping.")

    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(cfg["seed"], int):
        raise ValueError("Config 'seed' must be an integer.")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config 'window' must be a positive integer.")
    if not isinstance(cfg["version"], str):
        raise ValueError("Config 'version' must be a string.")

    logger.info(f"Config loaded: seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}")
    return cfg


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("Dataset contains no rows.")

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")

    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Column 'close' must be numeric.")

    logger.info(f"Dataset loaded: {len(df)} rows, columns={list(df.columns)}")
    return df


def compute_rolling_mean(series: pd.Series, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean. The first (window-1) rows will be NaN
    (min_periods=window) and are excluded from signal computation.
    """
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    logger.info(f"Rolling mean computed: window={window}, NaN rows={rolling_mean.isna().sum()}")
    return rolling_mean


def compute_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (set to NaN).
    """
    signal = pd.Series(np.nan, index=close.index)
    valid = rolling_mean.notna()
    signal[valid] = (close[valid] > rolling_mean[valid]).astype(int)
    valid_count = valid.sum()
    logger.info(f"Signal generated: {valid_count} valid rows, {(~valid).sum()} excluded (warm-up NaNs)")
    return signal


def main():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",   required=True, help="Path to input CSV")
    parser.add_argument("--config",  required=True, help="Path to YAML config")
    parser.add_argument("--output",  required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"Args: input={args.input}, config={args.config}, output={args.output}, log={args.log_file}")

    start_time = time.time()
    version = "unknown"

    try:
        # 1. Load + validate config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]

        # 2. Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: {seed}")

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean
        logger.info("Computing rolling mean...")
        df["rolling_mean"] = compute_rolling_mean(df["close"], window, logger)

        # 5. Signal
        logger.info("Generating signal...")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"], logger)

        # 6. Metrics
        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate    = float(valid_signals.mean())
        latency_ms     = int((time.time() - start_time) * 1000)

        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate:.4f}, latency_ms={latency_ms}")

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics, logger)
        logger.info("Job completed successfully")
        logger.info("=" * 60)

        # Print final metrics to stdout
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, error_metrics, logger)
        logger.info("=" * 60)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
