import hashlib
import json
import pandas as pd
from pipeline.recovery import already_current


def test_recovery_skips_only_verified_current_snapshot_and_validation(tmp_path):
    now = pd.Timestamp("2026-11-30T23:30:00Z")
    data = tmp_path
    (data / "validation").mkdir()
    (data / "s.csv.gz").write_bytes(b"test")
    (data / "s.meta.json").write_text("{}")
    pointer = {"trading_day": "2026-11-30", "snapshot": "s.csv.gz",
               "meta": "s.meta.json", "snapshot_sha256": hashlib.sha256(b"test").hexdigest()}
    (data / "latest.json").write_text(json.dumps(pointer))
    assert not already_current(data, now=now)
    (data / "validation/summary.json").write_text(json.dumps({"latest_evaluation_day": "2026-11-27"}))
    assert not already_current(data, now=now)
    (data / "validation/summary.json").write_text(json.dumps({"latest_evaluation_day": "2026-11-30"}))
    assert already_current(data, now=now)
    (data / "s.csv.gz").write_bytes(b"corrupt")
    assert not already_current(data, now=now)
