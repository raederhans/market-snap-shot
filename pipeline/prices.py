"""Daily OHLCV for the whole universe.

One provider (Yahoo Finance through yfinance, unofficial), pulled in full on every
run: no price cache, no second source, no substitute when a symbol is missing.
"""
from __future__ import annotations
import logging
import os
import pathlib
import sys
import time
import pandas as pd
from stock_research.core import require_ohlcv, DataQualityError
from . import gates
from .universe import yahoo_symbol

PROVIDER = 'Yahoo Finance via yfinance (unofficial; split- and dividend-adjusted, auto_adjust=True)'
FIELDS = ['open', 'high', 'low', 'close', 'volume']
FLOAT_NOISE = 1e-9  # relative; adjustment arithmetic, far below one cent on any listed price


def _yf_download(tickers, start, end):
    import yfinance as yf
    logging.getLogger('yfinance').setLevel(logging.CRITICAL)  # per-symbol misses are counted, not logged
    # yfinance defaults to one request per CPU. Bound bursts on large machines.
    return yf.download(tickers, start=start, end=end, interval='1d', auto_adjust=True, actions=False,
                       group_by='ticker', threads=min(8, os.cpu_count() or 1), progress=False)


def _batch(download, batch, start, end):
    """One request for up to batch_size symbols -> {symbol: frame}; an error counts as nothing."""
    try:
        frame = download([yahoo_symbol(s) for s in batch], start, end)
    except Exception as exc:  # network, rate limit or an all-empty reply: retried by the caller
        print(f'batch starting {batch[0]} failed: {type(exc).__name__}', file=sys.stderr)
        return {}
    out = {}
    if frame is None or frame.empty:
        return out
    present = set(frame.columns.get_level_values(0))
    for symbol in batch:
        y = yahoo_symbol(symbol)
        if y not in present:
            continue
        d = frame[y].rename(columns=str.lower)
        if not set(FIELDS) <= set(d.columns):
            continue
        # Rows padded to other symbols' dates are empty, and Yahoo can return a session with a
        # null close while it is unsettled. Neither is a bar: dropping them leaves the symbol
        # stale or gapped downstream. Nothing is filled in.
        d = d[FIELDS].dropna()
        if len(d):
            out[symbol] = d
    return out


def fetch_yahoo(symbols, start, end, *, batch_size, max_attempts, backoff_seconds, pause_seconds,
                download=_yf_download, sleep=time.sleep, session_closes=None, benchmark=None, audit=None):
    """symbols, start, end (exclusive) -> {symbol: OHLCV frame indexed by session date}.

    Symbols use the directory spelling (BRK.B). A symbol Yahoo has nothing for is
    absent from the result. Each retry pass regroups only unresolved symbols.
    When given completed XNYS sessions, check the trailing window on every
    symbol and validate the benchmark before requesting the whole universe.
    """
    if batch_size < 1 or max_attempts < 1 or pause_seconds < 0 or backoff_seconds < 0:
        raise ValueError('invalid price batch or retry settings')
    if benchmark is not None and (benchmark not in symbols or session_closes is None):
        raise ValueError('benchmark preflight requires a requested benchmark and completed sessions')
    out = {}
    passes = [] if audit is None else audit.setdefault('passes', [])
    expected = None
    if session_closes is not None:
        if session_closes.empty or session_closes.index[-1] >= pd.Timestamp(end):
            raise ValueError('completed sessions must precede the exclusive end')
        expected = session_closes.index[-1]

    def collect(pending, stage):
        for attempt in range(max_attempts):
            if not pending:
                return
            # One backoff per pass, even if every batch missed a few symbols.
            if attempt:
                sleep(backoff_seconds * 2 ** (attempt - 1))
            size = min(batch_size, max(10, batch_size // (2 ** attempt)))
            # yfinance caches historical requests in-process. Ask for a slightly
            # longer history on retry, then trim to the identical original window.
            query_start = (pd.Timestamp(start) - pd.Timedelta(days=attempt)).date()
            batches = [pending[i:i + size] for i in range(0, len(pending), size)]
            for number, batch in enumerate(batches, 1):
                if number > 1:
                    sleep(pause_seconds)
                for symbol, frame in _batch(download, batch, str(query_start), str(end)).items():
                    if attempt:
                        frame = frame[frame.index.tz_localize(None) >= pd.Timestamp(start)]
                    if frame.empty:
                        continue
                    # Always select one whole response. A later empty/older reply
                    # cannot erase a previously observed (but still stale) history.
                    previous = out.get(symbol)
                    if previous is None or (frame.index[-1] >= previous.index[-1] and len(frame) >= len(previous)):
                        out[symbol] = frame
                if number % 10 == 0 or number == len(batches):
                    print(f'prices: {stage} pass {attempt + 1} batch {number}/{len(batches)}, '
                          f'{len(out)} symbols with data', file=sys.stderr)
            missing = [s for s in pending if s not in out]
            stale, gaps = [], []
            if expected is not None:
                for symbol in pending:
                    if symbol not in out:
                        continue
                    dates = out[symbol].index
                    if dates[-1].date() != expected.date():
                        stale.append(symbol)
                        continue
                    # A short contiguous history alone does not imply missing bars.
                    window = gates.required_window(len(dates), benchmark=symbol == benchmark)
                    if not dates[-window:].tz_localize(None).equals(session_closes.index[-window:]):
                        gaps.append(symbol)
            passes.append(dict(stage=stage, attempt=attempt + 1, requested=len(pending),
                               no_data=len(missing), stale=len(stale), history_gaps=len(gaps)))
            pending = missing + stale + gaps
            if pending:
                print(f'prices: {stage} pass {attempt + 1}, no_data={len(missing)}, stale={len(stale)}, '
                      f'history_gaps={len(gaps)}, first unresolved: {", ".join(pending[:8])}', file=sys.stderr)

    if benchmark is not None:
        collect([benchmark], 'benchmark')
        if benchmark in out:
            try:
                bars = session_bars(out[benchmark], session_closes)
            except DataQualityError as exc:
                raise gates.IntegrityError(f'benchmark {benchmark} failed validation: {exc}') from exc
            gates.check_benchmark({benchmark: bars}, benchmark, session_closes.iloc[-1])
        else:
            raise gates.IntegrityError(f'benchmark {benchmark} was not fetched')
    collect([s for s in symbols if s != benchmark], 'universe')
    return out


def session_bars(raw, session_closes):
    """Stamp daily bars with their XNYS session close (UTC) and validate them.

    session_closes maps completed session dates to close times. A bar on any
    other date, or OHLCV that core.require_ohlcv rejects, raises DataQualityError.
    """
    dates = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    if not dates.isin(session_closes.index).all():
        raise DataQualityError('bar dated outside completed XNYS sessions')
    d = raw.astype(float)
    d.index = pd.DatetimeIndex(session_closes.loc[dates])
    return require_ohlcv(_snap_float_noise(d), min_rows=1)


def _snap_float_noise(d):
    """Undo one-ulp OHLC inversions created by price adjustment.

    auto_adjust scales each field separately, so a high (low) that equalled the
    open or close can land a float step below (above) it and fail validation.
    Only differences within FLOAT_NOISE are snapped; real inconsistencies still raise.
    """
    top, bottom = d[['open', 'close']].max(axis=1), d[['open', 'close']].min(axis=1)
    d['high'] = d.high.mask((d.high < top) & (top - d.high <= FLOAT_NOISE * top), top)
    d['low'] = d.low.mask((d.low > bottom) & (d.low - bottom <= FLOAT_NOISE * bottom), bottom)
    return d


def write_closes(path, bars):
    """Adjusted closes of this run as one gzip CSV: a row per session date, a column per symbol with usable bars.

    Scratch input for pipeline.validate, kept outside the published directory. An empty
    cell means the symbol has no bar that session. Written under a temporary name and
    renamed, so a reader never sees half a file.
    """
    frame = pd.concat({symbol: d.close for symbol, d in bars.items()}, axis=1).sort_index()
    frame.index = [stamp.tz_convert('America/New_York').date().isoformat() for stamp in frame.index]
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    frame.to_csv(partial, index_label='session', compression='gzip')   # full float repr: read back exactly
    os.replace(partial, path)


def read_closes(path):
    """The matrix written by write_closes: ISO session dates ascending, one column per symbol, NaN = no bar."""
    return pd.read_csv(path, index_col='session', compression='gzip', float_precision='round_trip')   # the default parser is not exact
