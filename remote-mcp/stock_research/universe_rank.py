"""Cross-sectional relative-strength ranking for one completed session.

Pure functions: no network, no storage, no buy/sell signal. The caller supplies
validated daily OHLCV (see core.require_ohlcv) for every symbol and the benchmark.

RS strength is the community approximation used by Fred6725/relative-strength
(https://github.com/Fred6725/relative-strength, Apache-2.0):
    strength = 0.4*R63 + 0.2*R126 + 0.2*R189 + 0.2*R252
    rs_vs_benchmark = (1 + strength_symbol) / (1 + strength_benchmark)
where R_n is the return over the latest n sessions. It is NOT the proprietary
IBD RS Rating. Deliberate differences from that repository's code: R_n spans
exactly n sessions (the repository takes the last n prices, so n-1 sessions); a
symbol with too few bars gets no value (the repository shortens the window); and
percentiles are mid-rank instead of pd.qcut(duplicates='drop'), whose bin count
silently shrinks when values tie.
"""
from __future__ import annotations
import math
import numpy as np
from .core import DataQualityError, finite_or_none
from . import technical_intelligence as ti

VERSION = '1.1.0'
RS_WEIGHTS = ((63, .4), (126, .2), (189, .2), (252, .2))
BARS_FOR_RS = 253  # R252 needs the close 252 sessions before the latest one
STOCK, ETF = 'stock', 'etf'
# Row status. Only 'ranked' rows form the percentile population; 'reference' rows
# (ETFs) are scored against that population without joining it.
RANKED, REFERENCE = 'ranked', 'reference'
FEATURES = ('close', 'avg_dollar_volume_50d', 'atr14_pct', 'return_63d_pct', 'return_126d_pct',
            'return_189d_pct', 'return_252d_pct', 'rs_strength_pct', 'rs_vs_benchmark', 'momentum_12_1_pct')
RECENT_WINDOWS = (5, 10, 20, 21, 42, 63)
SHORT_WEIGHTS = ((5, .2), (10, .3), (20, .5))
MEDIUM_WEIGHTS = ((21, .5), (42, .3), (63, .2))
MOMENTUM_FEATURES = tuple(f'return_{n}d_pct' for n in RECENT_WINDOWS if n != 63) + (
    'relative_20d_pct', 'relative_63d_pct', 'drawdown_20d_pct', 'drawdown_63d_pct',
    'max_drawdown_20d_pct', 'max_drawdown_63d_pct', 'drawdown_atr_63d',
    'distance_sma20_pct', 'distance_sma50_pct', 'sma20_slope_10d_pct',
    'days_below_sma50', 'downside_capture_63d_pct', 'downside_days_63d',
    'risk_adjusted_momentum_20d')
MOMENTUM_RANKS = tuple(f'rs_{n}d_percentile' for n in RECENT_WINDOWS) + (
    'rs_short_score', 'rs_medium_score', 'rs_short_percentile', 'rs_medium_percentile',
    'rs_short_change_20d', 'rs_medium_change_20d', 'momentum_balance_score',
    'trend_damage_score', 'momentum_class')
TEMPLATE_FIELDS = ('sma50', 'sma150', 'sma200', 'distance_from_52w_high_pct', 'distance_from_52w_low_pct',
                   'trend_template_status', 'trend_template_passed')
# The eight checks of technical_intelligence.template, in its order (a test keeps them in sync).
TEMPLATE_CHECKS = ('above_150_and_200', '150_above_200', '200_rising_21_sessions', '50_above_150_and_200',
                   'above_50', 'at_least_30pct_above_low', 'within_25pct_of_high', 'rs_percentile_at_least_70')
COLUMNS = (('symbol', 'group', 'status', 'last_bar_date', 'bars') + FEATURES + ('rs_percentile',)
           + TEMPLATE_FIELDS + tuple('tt_' + name for name in TEMPLATE_CHECKS) + MOMENTUM_FEATURES + MOMENTUM_RANKS)


def trailing_return(close, n):
    """Return over the latest n sessions, or None: never a shorter window."""
    if len(close) <= n:
        return None
    return finite_or_none(close.iloc[-1] / close.iloc[-n - 1] - 1)


def rs_strength(close):
    parts = [trailing_return(close, n) for n, _ in RS_WEIGHTS]
    if any(p is None for p in parts):
        return None
    return sum(w * p for (_, w), p in zip(RS_WEIGHTS, parts))


def momentum_12_1(close):
    """Return from 252 to 21 sessions ago: 12-month momentum skipping the latest month."""
    if len(close) < BARS_FOR_RS:
        return None
    return finite_or_none(close.iloc[-22] / close.iloc[-BARS_FOR_RS] - 1)


def percentile(value, population):
    """Mid-rank position of value in an ascending population, as an integer 1..99.

    p = 100 * (count below + half the count equal) / N, rounded half up and
    clamped to 1..99. Equal values therefore always share one percentile and N
    never changes the scale. A member of the population counts itself as equal.
    """
    below = np.searchsorted(population, value, 'left')
    equal = np.searchsorted(population, value, 'right') - below
    p = 100 * (below + .5 * equal) / len(population)
    return int(min(99, max(1, math.floor(p + .5))))


def symbol_features(d, benchmark, benchmark_strength):
    """Features of one symbol as of the benchmark's latest session.

    Returns (features, problem). problem is 'stale' when the last bar is not the
    benchmark's, 'history_gaps' when the trailing bars are not exactly the
    benchmark's sessions (an n-bar return would then span more than n sessions);
    both leave every feature None. A short history only blanks what it cannot cover.
    """
    out = dict.fromkeys(FEATURES)
    if d.index[-1] != benchmark.index[-1]:
        return out, 'stale'
    k = min(len(d), BARS_FOR_RS)
    if not d.index[-k:].equals(benchmark.index[-k:]):
        return out, 'history_gaps'
    c = d.close
    out['close'] = float(c.iloc[-1])
    if len(d) >= 50:
        out['avg_dollar_volume_50d'] = float((c * d.volume).iloc[-50:].mean())
    out['atr14_pct'] = finite_or_none(ti.feature_series(d).atr_pct.iloc[-1])  # existing Wilder ATR
    for n, _ in RS_WEIGHTS:
        r = trailing_return(c, n)
        out[f'return_{n}d_pct'] = None if r is None else 100 * r
    strength = rs_strength(c)
    if strength is not None:
        out['rs_strength_pct'] = 100 * strength
        out['rs_vs_benchmark'] = (1 + strength) / (1 + benchmark_strength)
    m = momentum_12_1(c)
    out['momentum_12_1_pct'] = None if m is None else 100 * m
    return out, None


def _status(group, problem, f, bars, min_price, min_avg_dollar_volume, min_bars):
    if problem:
        return problem
    if bars < min_bars:
        return 'insufficient_bars'
    if group == ETF:
        return REFERENCE  # liquidity floors define the stock pool only
    if f['close'] < min_price:
        return 'below_min_price'
    if f['avg_dollar_volume_50d'] < min_avg_dollar_volume:
        return 'below_min_dollar_volume'
    return RANKED


def _template_fields(d, rs_percentile):
    """Existing Minervini-inspired template, now fed a real cross-sectional percentile."""
    t = ti.template(d, rs_percentile=rs_percentile)  # 'insufficient_history' below 252 bars
    out = {f'sma{n}': t.get('ma', {}).get(str(n)) for n in (50, 150, 200)}
    for name in ('distance_from_52w_high_pct', 'distance_from_52w_low_pct'):
        out[name] = t.get(name)
    out.update(trend_template_status=t['status'], trend_template_passed=t.get('passed'))
    out.update({'tt_' + name: t['checks'].get(name) for name in TEMPLATE_CHECKS})
    return out


def recent_features(close, benchmark_close, atr_pct):
    """All windows end at the completed session; drawdowns use adjusted closes."""
    out = dict.fromkeys(MOMENTUM_FEATURES)
    for n in RECENT_WINDOWS:
        r = trailing_return(close, n)
        if n != 63:
            out[f'return_{n}d_pct'] = None if r is None else 100 * r
    for n in (20, 63):
        r, b = trailing_return(close, n), trailing_return(benchmark_close, n)
        if r is not None and b is not None and b > -1:
            out[f'relative_{n}d_pct'] = 100 * ((1 + r) / (1 + b) - 1)
        if len(close) >= n:
            window = close.iloc[-n:]
            out[f'drawdown_{n}d_pct'] = float(100 * (window.iloc[-1] / window.max() - 1))
            out[f'max_drawdown_{n}d_pct'] = float(100 * (window / window.cummax() - 1).min())
    if atr_pct is not None and atr_pct > 0 and out['drawdown_63d_pct'] is not None:
        out['drawdown_atr_63d'] = -out['drawdown_63d_pct'] / atr_pct
    for n in (20, 50):
        if len(close) >= n:
            out[f'distance_sma{n}_pct'] = float(100 * (close.iloc[-1] / close.iloc[-n:].mean() - 1))
    if len(close) >= 30:
        out['sma20_slope_10d_pct'] = float(100 * (close.iloc[-20:].mean() / close.iloc[-30:-10].mean() - 1))
    if len(close) >= 50:
        below = (close < close.rolling(50).mean()).iloc[49:]
        out['days_below_sma50'] = next((i for i, v in enumerate(reversed(below.tolist())) if not v), len(below))
    if len(close) >= 64 and len(benchmark_close) >= 64:
        x = close.iloc[-64:].pct_change().iloc[1:].to_numpy()
        b = benchmark_close.iloc[-64:].pct_change().iloc[1:].to_numpy()
        down = b < 0
        out['downside_days_63d'] = int(down.sum())
        if down.sum() >= 10 and abs(b[down].sum()) >= .01:
            out['downside_capture_63d_pct'] = float(100 * x[down].sum() / b[down].sum())
        vol = float(np.std(x[-20:] - b[-20:], ddof=1))
        if vol > 1e-12:
            out['risk_adjusted_momentum_20d'] = out['relative_20d_pct'] / 100 / (vol * math.sqrt(20))
    return out


def momentum_classification(row):
    """Experimental descriptive labels, not a validated entry or exit rule."""
    short, medium, long = (row.get(k) for k in ('rs_short_percentile', 'rs_medium_percentile', 'rs_percentile'))
    a, b, slope, dd, rel = (row.get(k) for k in ('distance_sma20_pct', 'distance_sma50_pct',
        'sma20_slope_10d_pct', 'drawdown_63d_pct', 'relative_20d_pct'))
    if any(v is None for v in (short, medium, long, a, b, slope, dd, rel)):
        return None, None
    # Four transparent damage checks; threshold hypotheses, not probabilities.
    damage = 25 * sum((a < 0, b < 0, slope < 0, dd <= -20))
    if long >= 70 and short < 50 and damage >= 50:
        label = 'fading_leader'
    elif damage >= 50 and short >= 65 and a >= 0 and rel > 0:
        label = 'recovery_candidate'
    elif damage < 50 and min(short, medium, long) >= 70 and a >= 0 and b >= 0:
        label = 'established_leader'
    elif damage < 50 and short >= 80 and medium >= 65 and long < 70 and a >= 0 and b >= 0:
        label = 'emerging_leader'
    else:
        label = 'unclassified'
    return damage, label


def _recent_scores(rows):
    """Compute component percentiles, then re-rank weighted scores; ETFs never define distributions."""
    eligible = [r for r in rows if r['status'] in (RANKED, REFERENCE)]
    pool = [r for r in eligible if r['status'] == RANKED]
    for n in RECENT_WINDOWS:
        k, dest = f'return_{n}d_pct', f'rs_{n}d_percentile'
        population = np.sort([r[k] for r in pool])
        for r in eligible:
            r[dest] = percentile(r[k], population)
    for name, weights in (('short', SHORT_WEIGHTS), ('medium', MEDIUM_WEIGHTS)):
        k = f'rs_{name}_score'
        for r in eligible:
            r[k] = sum(w * r[f'rs_{n}d_percentile'] for n, w in weights)
        population = np.sort([r[k] for r in pool])
        for r in eligible:
            r[f'rs_{name}_percentile'] = percentile(r[k], population)


def _add_recent(rows, bars, benchmark, floors, scored):
    for row in rows:
        row.update(dict.fromkeys(MOMENTUM_FEATURES + MOMENTUM_RANKS))
        if row['close'] is not None:
            row.update(recent_features(bars[row['symbol']].close, benchmark.close, row['atr14_pct']))
    if not scored:
        return
    _recent_scores(rows)
    # Historical ranks reconstructed at t-20 using the available present-day universe.
    # Reapply the original price/liquidity/history floors on the earlier date; no future bars.
    old = []
    for row in rows:
        d = bars[row['symbol']]
        if len(d) < floors['min_bars'] + 20 or len(benchmark) < BARS_FOR_RS + 20:
            continue
        d = d.iloc[:-20]
        b = benchmark.iloc[:-20]
        if not d.index[-BARS_FOR_RS:].equals(b.index[-BARS_FOR_RS:]):
            continue
        if row['group'] == STOCK and (d.close.iloc[-1] < floors['min_price'] or
                (d.close * d.volume).iloc[-50:].mean() < floors['min_avg_dollar_volume']):
            continue
        old.append({'symbol': row['symbol'], 'status': RANKED if row['group'] == STOCK else REFERENCE,
                    **{f'return_{n}d_pct': 100 * trailing_return(d.close, n) for n in RECENT_WINDOWS}})
    previous = {}
    if sum(r['status'] == RANKED for r in old) >= max(1, floors['min_population']):
        _recent_scores(old)
        previous = {r['symbol']: r for r in old}
    for row in rows:
        if row['status'] not in (RANKED, REFERENCE):
            continue
        prior = previous.get(row['symbol'])
        if prior:
            for name in ('short', 'medium'):
                row[f'rs_{name}_change_20d'] = row[f'rs_{name}_percentile'] - prior[f'rs_{name}_percentile']
        row['momentum_balance_score'] = (.4 * row['rs_short_percentile'] +
                                          .4 * row['rs_medium_percentile'] + .2 * row['rs_percentile'])
        row['trend_damage_score'], row['momentum_class'] = momentum_classification(row)


def rank_universe(bars, benchmark, groups, *, min_price, min_avg_dollar_volume, min_bars, min_population):
    """Rank {symbol: OHLCV} against the benchmark; one row (COLUMNS) per symbol, sorted by symbol.

    groups maps each symbol to 'stock' or 'etf'. Stocks passing the floors are
    'ranked' and receive a percentile within that pool; ETFs are 'reference' and
    are placed on the same stock distribution. Every other status has no percentile.
    """
    if min_bars < BARS_FOR_RS:
        raise ValueError(f'min_bars must be at least {BARS_FOR_RS} so every ranked symbol has all four RS windows')
    benchmark_strength = rs_strength(benchmark.close)
    if benchmark_strength is None:
        raise DataQualityError(f'benchmark needs at least {BARS_FOR_RS} bars')
    rows = []
    for symbol in sorted(bars):
        d = bars[symbol]
        f, problem = symbol_features(d, benchmark, benchmark_strength)
        status = _status(groups[symbol], problem, f, len(d), min_price, min_avg_dollar_volume, min_bars)
        rows.append({'symbol': symbol, 'group': groups[symbol], 'status': status,
                     'last_bar_date': d.index[-1].tz_convert('America/New_York').date().isoformat(),
                     'bars': len(d), **f, 'rs_percentile': None})
    population = np.sort([r['rs_strength_pct'] for r in rows if r['status'] == RANKED])
    # Fewer names than the scale has steps: leave every percentile unknown rather than stretch it.
    scored = len(population) >= max(1, min_population)
    for row in rows:
        if scored and row['status'] in (RANKED, REFERENCE):
            row['rs_percentile'] = percentile(row['rs_strength_pct'], population)
        if row['close'] is None:  # stale or gapped: nothing is known as of this session
            row.update(dict.fromkeys(COLUMNS[COLUMNS.index('sma50'):]))
        else:
            row.update(_template_fields(bars[row['symbol']], row['rs_percentile']))
    _add_recent(rows, bars, benchmark, dict(min_bars=min_bars, min_price=min_price,
                min_avg_dollar_volume=min_avg_dollar_volume, min_population=min_population), scored)
    return rows
