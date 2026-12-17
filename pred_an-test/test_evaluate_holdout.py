"""Regression tests for the independent evaluation command."""

import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from detect import LABELS, NORMAL_FILE, SENSORS


ROOT = Path(__file__).resolve().parent
KNOWN_START = datetime(2020, 2, 1, 12)
HOLDOUT_START = datetime(2030, 2, 1, 12)
POINTS = 125


def experiment(start, level, *, render=None, labeled=True, reverse_columns=False):
    columns = ["datetime", *SENSORS, *(LABELS if labeled else [])]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns[::-1] if reverse_columns else columns, delimiter=";")
    writer.writeheader()
    for index in range(POINTS):
        time = start + timedelta(seconds=index)
        row = dict(zip(SENSORS, (level + index + channel / 16 for channel in range(len(SENSORS))), strict=True))
        row["datetime"] = render(time, index) if render else time.isoformat(sep=" ")
        if labeled:
            row.update(anomaly=int(index >= 122), changepoint=int(index == 122))
        writer.writerow(row)
    return stream.getvalue()


class EvaluateHoldoutTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="pump-holdout-test-"))
        self.directory = Path(directory)
        self.known = self.directory / "known.zip"
        with ZipFile(self.known, "x") as archive:
            archive.writestr(NORMAL_FILE, experiment(KNOWN_START, 10, labeled=False))

    def run_evaluation(self, records, *arguments, scenario="case"):
        holdout = self.directory / f"holdout-{scenario}.zip"
        output = self.directory / scenario
        with ZipFile(holdout, "x") as archive:
            for name, contents in records.items():
                archive.writestr(name, contents)
        completed = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(ROOT / "evaluate_holdout.py"), "--known", str(self.known),
             "--holdout", str(holdout), "--output", str(output), *arguments],
            capture_output=True, text=True, encoding="utf-8",
        )
        return completed, output

    def assert_rejected(self, run, output, message):
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertIn(message, run.stderr)
        self.assertFalse(output.exists())

    def test_mixed_offsets_are_normalized_and_original_times_are_exported(self):
        plus_three = timezone(timedelta(hours=3))

        def mixed(time, index):
            local = time.replace(tzinfo=plus_three)
            return (local if index < 60 else local.astimezone(timezone.utc)).isoformat()

        run, output = self.run_evaluation({
            "data/a.csv": experiment(HOLDOUT_START, 1000),
            "data/b.csv": experiment(HOLDOUT_START + timedelta(days=1), 2000, render=mixed),
        }, "--known-offset=+03:00", "--holdout-offset=+03:00")
        self.assertEqual(run.returncode, 0, run.stderr)
        summary = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["experiments"], summary["rows"]), (2, 2 * POINTS))
        self.assertEqual(summary["holdout_start"], "2030-02-01 09:00:00+00:00")
        self.assertEqual(summary["holdout_end"], "2030-02-02 09:02:04+00:00")
        with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(rows[0]["datetime_original"], "2030-02-01 12:00:00")
        self.assertEqual(rows[0]["datetime"], "2030-02-01 09:00:00+00:00")
        self.assertEqual(rows[POINTS]["datetime_original"], "2030-02-02T12:00:00+03:00")
        self.assertEqual(rows[POINTS + 60]["datetime"], "2030-02-02 09:01:00+00:00")
        self.assertEqual(rows[POINTS + 60]["gap_before"], "0")

    def test_naive_time_requires_an_offset_for_each_archive(self):
        records = {"data/a.csv": experiment(HOLDOUT_START, 1000)}
        for scenario, arguments, message in (
            ("known", (), "--known-offset"),
            ("holdout", ("--known-offset=+00:00",), "--holdout-offset"),
        ):
            with self.subTest(scenario=scenario):
                run, output = self.run_evaluation(records, *arguments, scenario=scenario)
                self.assert_rejected(run, output, message)

    def test_different_offset_representations_of_one_experiment_are_duplicates(self):
        plus_two = timezone(timedelta(hours=2))

        def as_utc(time, _):
            return time.replace(tzinfo=plus_two).astimezone(timezone.utc).isoformat()
        run, output = self.run_evaluation({
            "data/a.csv": experiment(HOLDOUT_START, 1000),
            "data/b.csv": experiment(HOLDOUT_START, 1000, render=as_utc, reverse_columns=True),
        }, "--known-offset=+02:00", "--holdout-offset=+02:00")
        self.assert_rejected(run, output, "Duplicate holdout experiments: data/a.csv and data/b.csv")

    def test_known_archive_overlap_is_checked_by_instant_and_sensor_vector(self):
        plus_three = timezone(timedelta(hours=3))

        def as_utc(time, _):
            return time.replace(tzinfo=plus_three).astimezone(timezone.utc).isoformat()
        for scenario, record, message in (
            ("timestamp", experiment(KNOWN_START, 1000, render=as_utc),
             f"{POINTS} timestamps, 0 exact sensor vectors"),
            ("vector", experiment(HOLDOUT_START, 10, render=as_utc),
             f"0 timestamps, {POINTS} exact sensor vectors"),
        ):
            with self.subTest(scenario=scenario):
                run, output = self.run_evaluation(
                    {"data/a.csv": record}, "--known-offset=+03:00", scenario=scenario,
                )
                self.assert_rejected(run, output, message)

    def test_reversed_instants_are_rejected_after_normalization(self):
        def reversed_instants(time, index):
            return time.isoformat() + ("+00:00" if index == 0 else "+01:00")

        run, output = self.run_evaluation(
            {"data/a.csv": experiment(HOLDOUT_START, 1000, render=reversed_instants)},
            "--known-offset=+00:00",
        )
        self.assert_rejected(run, output, "data/a.csv: timestamps must strictly increase")


if __name__ == "__main__":
    unittest.main()
