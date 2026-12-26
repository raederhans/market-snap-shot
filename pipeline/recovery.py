"""Skip redundant scheduled downloads only when both published records are current."""
from __future__ import annotations
import hashlib
import json
import pathlib
import sys
import pandas as pd
from .gates import completed_sessions


def already_current(data_dir, *, now=None):
    data = pathlib.Path(data_dir)
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    completed = completed_sessions(now)
    if completed.empty:
        return False
    day = completed.index[-1].date().isoformat()
    try:
        pointer = json.loads((data / "latest.json").read_text(encoding="utf-8"))
        validation = json.loads((data / "validation" / "summary.json").read_text(encoding="utf-8"))
        if pointer["trading_day"] != day or validation["latest_evaluation_day"] != day:
            return False
        snapshot = (data / pointer["snapshot"]).resolve()
        meta = (data / pointer["meta"]).resolve()
        if not snapshot.is_relative_to(data.resolve()) or not meta.is_relative_to(data.resolve()):
            return False
        if not meta.is_file():
            return False
        from .repair import gaps
        return hashlib.sha256(snapshot.read_bytes()).hexdigest() == pointer["snapshot_sha256"] and not gaps(data, completed)
    except (OSError, ValueError, TypeError, KeyError):
        return False


if __name__ == "__main__":
    # Shell receives a boolean on stdout; missing/corrupt metadata triggers recovery.
    print("true" if already_current(sys.argv[1]) else "false")
