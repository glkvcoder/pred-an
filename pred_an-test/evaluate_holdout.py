"""Evaluate a frozen detector on previously unseen complete pump experiments."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from detect import (
    MAX_GAP_SECONDS, NORMAL_FILE, NOTEBOOK_PATH, PRIMARY, PROCESS, SENSORS, STARTUP_SECONDS,
    events_for, metrics, predictions_for, read_archive, score_run, write_csv,
)


UTC_OFFSET = r"[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]"
TIMESTAMP = re.compile(
    rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}[ T][0-9]{{2}}:[0-9]{{2}}:[0-9]{{2}}"
    rf"(?:\.[0-9]{{1,9}})?(?P<offset>Z|{UTC_OFFSET})?"
)


def parse_offset(value):
    if re.fullmatch(UTC_OFFSET, value) is None:
        raise argparse.ArgumentTypeError("expected an explicit UTC offset like +00:00 or -05:00")
    return value


def normalize_timestamps(values, *, default_offset, option):
    timestamps = values.astype("string").str.strip()
    if not timestamps.str.fullmatch(TIMESTAMP, na=False).all():
        raise ValueError("expected ISO 8601 timestamps with seconds and optional Z or ±HH:MM")
    naive = timestamps.str.extract(TIMESTAMP, expand=False).isna()
    if naive.any():
        if default_offset is None:
            raise ValueError(f"timestamps without offsets require {option}=±HH:MM from the data provider")
        timestamps = timestamps.mask(naive, timestamps + default_offset)
    return pd.to_datetime(timestamps, format="ISO8601", utc=True).dt.as_unit("ns")


def reject_duplicate_experiments(experiments):
    seen = {}
    for name, frame in experiments.items():
        timestamps = frame["datetime"].array.asi8
        signals = frame[list(SENSORS)].to_numpy(dtype=np.float64, copy=True)
        signals[signals == 0] = 0.0
        # Compare parsed observations independently of the CSV format and annotations.
        signature = (timestamps.tobytes(), signals.tobytes())
        if signature in seen:
            raise ValueError(f"Duplicate holdout experiments: {seen[signature]} and {name}")
        seen[signature] = name


def evaluate(known_path, holdout_path, model_path, out, *, known_offset=None, holdout_offset=None):
    model = json.loads(model_path.read_text(encoding="utf-8"))
    if (model["primary_method"] != PRIMARY
            or model["startup_seconds"] != STARTUP_SECONDS
            or model["max_gap_seconds"] != MAX_GAP_SECONDS
            or model["process_sensors"] != [SENSORS[index] for index in PROCESS]):
        raise ValueError("Frozen model settings do not match this detector")
    reference = {
        key: np.array([values[sensor] for sensor in SENSORS])
        for key, values in model["reference"].items()
    }
    known_time = partial(normalize_timestamps, default_offset=known_offset, option="--known-offset")
    holdout_time = partial(normalize_timestamps, default_offset=holdout_offset, option="--holdout-offset")
    known = pd.concat(read_archive(known_path, normalize_time=known_time).values(), ignore_index=True)
    heldout = read_archive(holdout_path, require_reference=False, normalize_time=holdout_time)
    if NORMAL_FILE in heldout:
        raise ValueError("Holdout must contain labeled experiments with both annotation columns")
    reject_duplicate_experiments(heldout)
    new = pd.concat(heldout.values(), ignore_index=True)
    shared_times = int(new["datetime"].isin(known["datetime"]).sum())
    known_values = pd.MultiIndex.from_frame(known[list(SENSORS)])
    new_values = pd.MultiIndex.from_frame(new[list(SENSORS)])
    shared_signals = int(new_values.isin(known_values).sum())
    if shared_times or shared_signals:
        raise ValueError(f"Holdout overlap: {shared_times} timestamps, {shared_signals} exact sensor vectors")

    chosen = {PRIMARY: model["selected"][PRIMARY]}
    predictions, file_metrics = [], []
    for name, frame in heldout.items():
        scores, startup, gaps = score_run(frame, reference)
        table = predictions_for(frame, name, "independent_holdout", chosen, scores, startup, gaps)
        table.insert(table.columns.get_loc("datetime") + 1, "datetime_original", frame["datetime_original"])
        _, _, event_counts = events_for(table, gaps)
        file_metrics.append({
            "file": name, "first": str(frame["datetime"].iat[0]), "last": str(frame["datetime"].iat[-1]),
            "startup_anomaly_points": int(frame.loc[startup, "anomaly"].sum()),
            **metrics(table["anomaly"].to_numpy(dtype=bool),
                      table[f"{PRIMARY}_alert"].to_numpy(dtype=bool), table[f"{PRIMARY}_score"].to_numpy()),
            **event_counts,
        })
        predictions.append(table)
    points = pd.concat(predictions, ignore_index=True)
    summary = {
        "sha256": {label: sha256(path.read_bytes()).hexdigest() for label, path in {
            "known_archive": known_path, "holdout_archive": holdout_path, "model": model_path,
            "detector": Path(__file__).with_name("detect.py"), "evaluator": Path(__file__),
            "detector_notebook": NOTEBOOK_PATH,
        }.items()},
        "known_start": str(known["datetime"].min()),
        "known_end": str(known["datetime"].max()),
        "holdout_start": str(new["datetime"].min()),
        "holdout_end": str(new["datetime"].max()),
        "known_default_utc_offset": known_offset,
        "holdout_default_utc_offset": holdout_offset,
        "shared_timestamp_rows": shared_times, "shared_sensor_vector_rows": shared_signals,
        "experiments": len(heldout),
        **metrics(points["anomaly"].to_numpy(dtype=bool),
                  points[f"{PRIMARY}_alert"].to_numpy(dtype=bool), points[f"{PRIMARY}_score"].to_numpy()),
        **{key: sum(row[key] for row in file_metrics) for key in
           ("truth_events", "detected_truth_events", "alert_events", "nonoverlapping_alert_events")},
    }
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out, "predictions.csv", points)
    write_csv(out, "metrics_by_file.csv", file_metrics)
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known", type=Path, default=Path("2_вариант.zip"))
    parser.add_argument("--known-offset", type=parse_offset, help="UTC offset for unzoned known timestamps")
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--holdout-offset", type=parse_offset, help="UTC offset for unzoned holdout timestamps")
    parser.add_argument("--model", type=Path, default=Path("results/model.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        evaluate(args.known, args.holdout, args.model, args.output,
                 known_offset=args.known_offset, holdout_offset=args.holdout_offset)
    except (ValueError, FileExistsError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
