"""Derived session repairs, isolated from the original and forward records."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import pandas as pd
from stock_research import universe_rank as rank
from . import gates, prices, snapshot


def verified(root, day, recovered=False):
    folder = Path(root) / ('recovered' if recovered else 'snapshots') / day[:4]
    try:
        meta = json.loads((folder / (day + '.meta.json')).read_text(encoding='utf-8'))
        raw = (folder / (day + '.csv.gz')).read_bytes()
        return (meta['trading_day'] == day and
                (not recovered or meta.get('record_type') == 'retrospective') and
                hashlib.sha256(raw).hexdigest() == meta['files']['snapshot_sha256'])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def gaps(data, sessions, *, lookback=42):
    """Only earlier completed sessions since the start of this collection."""
    first = min((p.name[:10] for p in (Path(data) / 'snapshots').glob('*/*.csv.gz')), default=None)
    if first is None:
        return []
    days = [d.date().isoformat() for d in sessions.index[-lookback-1:-1]]
    return [d for d in days if d >= first and not verified(data, d) and not verified(data, d, True)]


def compute(bars, groups, sessions, day, config):
    """No observations after the session close may enter the percentile pools."""
    close = sessions.loc[pd.Timestamp(day)]
    start = close.normalize() - pd.Timedelta(days=config['prices']['history_calendar_days'])
    sliced = {}
    for symbol in groups:
        if symbol in bars:
            frame = bars[symbol].loc[start:close]
            if not frame.empty:
                sliced[symbol] = frame
    benchmark = config['benchmark']
    gates.check_benchmark(sliced, benchmark, close)
    gates.check_coverage(len(groups), len(sliced), config['gates']['min_fetch_success_ratio'])
    f = config['eligibility']
    rows = rank.rank_universe(sliced, sliced[benchmark], groups, min_price=f['min_price'],
                              min_avg_dollar_volume=f['min_avg_dollar_volume_50d'], min_bars=f['min_bars'],
                              min_population=f['min_ranked_stocks'])
    gates.check_stale(rows, config['gates']['max_stale_ratio'])
    gates.check_population(rows, f['min_ranked_stocks'])
    gates.check_references(rows, [s for s, g in groups.items() if g == rank.ETF])
    return rows


def write(out, day, rows, groups, config, *, directory_day, reason, retrieved_at, provider=None):
    """No latest pointer. Keep actual collection time and directory limitations."""
    cols = snapshot.published_columns(config['output']['exclude_columns'])
    raw = snapshot.csv_bytes(rows, cols)
    base = Path('recovered') / day[:4] / day
    missing = sorted(set(groups) - {r['symbol'] for r in rows})
    meta = {
        'record_type': 'retrospective', 'forward_eligible': False, 'trading_day': day,
        'generated_at': pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds'),
        'retrieved_at': retrieved_at, 'reason': reason, 'provider': provider or prices.PROVIDER,
        'directory_day': directory_day, 'rules_version': rank.VERSION,
        'limitation': 'Revised prices and a proxy symbol directory where dated membership was unavailable. Not a live signal.',
        'counts': {'requested': len(groups), 'rows': len(rows), 'missing': len(missing),
                   'ranked': sum(r['status'] == rank.RANKED for r in rows),
                   'stale': sum(r['status'] == 'stale' for r in rows)},
        'missing_symbols': missing, 'columns': cols, 'eligibility': config['eligibility'],
        'files': {'snapshot': base.as_posix() + '.csv.gz', 'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
                  'snapshot_bytes': len(raw)}
    }
    dest = Path(out) / base
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix('.csv.gz').open('xb') as fh:
        fh.write(raw)
    with dest.with_suffix('.meta.json').open('x', encoding='utf-8') as fh:
        json.dump(meta, fh, indent=2)
        fh.write('\n')
    return meta


def supplement(data, out, bars, groups, sessions, config, meta):
    for day in gaps(data, sessions):
        try:
            rows = compute(bars, groups, sessions, day, config)
        except gates.IntegrityError as exc:
            print(f'{day}: recovery deferred ({exc})', file=sys.stderr)
            continue
        summary = write(out, day, rows, groups, config, directory_day=meta['trading_day'],
                        reason='missing_snapshot', retrieved_at=meta['generated_at'], provider=meta['provider'])
        print(f"{day}: retrospective repair, {summary['counts']}", file=sys.stderr)
