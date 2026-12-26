"""Price fetch and bar validation with a mocked provider. No network."""
import numpy as np
import pandas as pd
import pytest
from pipeline import gates, prices
from stock_research.core import DataQualityError

DATES = pd.DatetimeIndex(['2025-11-25', '2025-11-26', '2025-11-28'])  # 27th is Thanksgiving
SETTINGS = dict(batch_size=2, max_attempts=3, backoff_seconds=20, pause_seconds=1.0)


def ohlcv(close=10.0, dates=DATES):
    c = np.full(len(dates), close)
    return pd.DataFrame({'Open': c, 'High': c * 1.01, 'Low': c * .99, 'Close': c, 'Volume': 1000.}, index=dates)


def reply(frames):
    """Shape of yf.download(group_by='ticker'): columns (Ticker, Price), rows padded to all dates."""
    return pd.concat(frames, axis=1, keys=list(frames), names=['Ticker', 'Price'])


class Provider:
    """Scripted stand-in for yf.download: one entry per call, an Exception entry is raised."""
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def __call__(self, tickers, start, end):
        self.calls.append((tuple(tickers), start, end))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def fetch(provider, symbols, **overrides):
    waits = []
    out = prices.fetch_yahoo(symbols, '2025-11-01', '2025-11-29', download=provider, sleep=waits.append,
                             **{**SETTINGS, **overrides})
    return out, waits


def test_batches_symbol_spelling_and_missing_symbols():
    empty = ohlcv().assign(Open=np.nan, High=np.nan, Low=np.nan, Close=np.nan, Volume=np.nan)
    provider = Provider(reply({'AAPL': ohlcv(), 'BRK-B': ohlcv(500.)}), reply({'MU': ohlcv(90.), 'NOPE': empty}),
                        reply({'SPY': ohlcv(700.)}))
    out, waits = fetch(provider, ['AAPL', 'BRK.B', 'MU', 'NOPE', 'SPY'], max_attempts=1)
    assert [c[0] for c in provider.calls] == [('AAPL', 'BRK-B'), ('MU', 'NOPE'), ('SPY',)]
    assert provider.calls[0][1:] == ('2025-11-01', '2025-11-29')
    assert set(out) == {'AAPL', 'BRK.B', 'MU', 'SPY'}          # directory spelling back, all-NaN symbol absent
    assert list(out['BRK.B'].columns) == prices.FIELDS and out['BRK.B'].close.iloc[-1] == 500.
    assert waits == [1.0, 1.0]                                 # pause between batches only, none after the last


def test_padded_rows_of_a_shorter_history_are_dropped():
    short = ohlcv(dates=DATES[1:]).reindex(DATES)              # no bar on the first date
    out, _ = fetch(Provider(reply({'AAPL': ohlcv(), 'IPO': short})), ['AAPL', 'IPO'])
    assert len(out['AAPL']) == 3 and list(out['IPO'].index) == list(DATES[1:])


def test_bar_with_a_null_close_is_dropped_not_filled():
    unsettled = ohlcv()
    unsettled.iloc[-1, unsettled.columns.get_loc('Close')] = np.nan   # seen live: volume present, close null
    out, _ = fetch(Provider(reply({'AAPL': ohlcv(), 'SNDK': unsettled})), ['AAPL', 'SNDK'])
    assert list(out['SNDK'].index) == list(DATES[:-1]) and not out['SNDK'].isna().any().any()   # stale downstream


def test_partial_batches_regroup_only_misses_and_back_off_once_per_pass():
    provider = Provider(reply({'AAPL': ohlcv()}), reply({'MSFT': ohlcv(), 'MU': ohlcv().assign(Close=np.nan)}),
                        reply({'MU': ohlcv(90.), 'AAPL': ohlcv(1.)}), reply({'BRK-B': ohlcv(500.)}))
    audit = {}
    out, waits = fetch(provider, ['AAPL', 'BRK.B', 'MSFT', 'MU'], audit=audit)
    assert [c[0] for c in provider.calls] == [('AAPL', 'BRK-B'), ('MSFT', 'MU'), ('BRK-B', 'MU'), ('BRK-B',)]
    assert [p['no_data'] for p in audit['passes']] == [2, 1, 0]
    assert [p['requested'] for p in audit['passes']] == [4, 2, 1]
    assert waits == [1.0, 20, 40]
    assert out['AAPL'].close.iloc[-1] == 10. and out['BRK.B'].close.iloc[-1] == 500.
    assert out['MU'].close.iloc[-1] == 90.


def test_limit_retry_batch_sizes_for_a_large_partial_failure():
    names = [f'X{i}' for i in range(100)]
    provider = Provider(reply({s: ohlcv() for s in names[:30]}), pd.DataFrame(), pd.DataFrame(),
                        *[reply({s: ohlcv() for s in names[k:k + 25]}) for k in (30, 55, 80)])
    out, waits = fetch(provider, names, batch_size=100)
    assert [len(c[0]) for c in provider.calls] == [100, 50, 20, 25, 25, 20]
    assert set(out) == set(names)
    assert waits == [20, 1., 40, 1., 1.]


def test_terminal_null_recovers_a_whole_new_history_clipped_to_the_request():
    stale = ohlcv(30.)
    stale.iloc[-1, stale.columns.get_loc('Close')] = np.nan
    extended = ohlcv(40., dates=DATES.insert(0, pd.Timestamp('2025-10-31')))
    provider = Provider(reply({'AAPL': ohlcv(), 'MU': stale}), reply({'MU': extended}))
    audit = {}
    out, waits = fetch(provider, ['AAPL', 'MU'], session_closes=sessions(), audit=audit)
    assert provider.calls[-1] == (('MU',), '2025-10-31', '2025-11-29')
    assert waits == [20] and [p['stale'] for p in audit['passes']] == [1, 0]
    assert out['MU'].index.equals(DATES) and (out['MU'].close == 40.).all()


def test_still_stale_is_never_filled_or_lost_on_an_empty_retry():
    provider = Provider(reply({'MU': ohlcv(dates=DATES[:-1])}), pd.DataFrame(),
                        reply({'MU': ohlcv(dates=DATES[:1])}))
    out, waits = fetch(provider, ['MU'], session_closes=sessions())
    assert out['MU'].index.equals(DATES[:-1]) and waits == [20, 40]


def test_retry_interior_gap_without_replacing_it_with_a_truncated_response():
    provider = Provider(reply({'IPO': ohlcv(dates=DATES[1:]), 'MU': ohlcv(dates=DATES[[0, 2]])}),
                        reply({'MU': ohlcv(dates=DATES[-1:])}), reply({'MU': ohlcv(30.)}))
    audit = {}
    out, _ = fetch(provider, ['IPO', 'MU'], session_closes=sessions(), audit=audit)
    assert [c[0] for c in provider.calls] == [('IPO', 'MU'), ('MU',), ('MU',)]
    assert [p['history_gaps'] for p in audit['passes']] == [1, 1, 0]
    assert out['MU'].index.equals(DATES) and (out['MU'].close == 30.).all()
    assert out['IPO'].index.equals(DATES[1:])


def test_preflight_only_downloads_the_universe_after_a_valid_benchmark():
    closes = sessions()
    dates = closes.index[-300:]
    spy = ohlcv(600., dates)
    provider = Provider(reply({'SPY': spy.iloc[:-1]}), reply({'SPY': spy}), reply({'MU': ohlcv()}))
    out = prices.fetch_yahoo(['MU', 'SPY'], dates[0].date(), '2025-11-29', session_closes=closes,
                             benchmark='SPY', download=provider, sleep=lambda _: None, **SETTINGS)
    assert [c[0] for c in provider.calls] == [('SPY',), ('SPY',), ('MU',)]
    assert out['SPY'].index.equals(dates)


def test_stale_benchmark_stops_before_fanout():
    provider = Provider(*[reply({'SPY': ohlcv(dates=DATES[:-1])}) for _ in range(3)])
    with pytest.raises(gates.IntegrityError, match='not the latest completed XNYS session'):
        fetch(provider, ['MU', 'SPY'], session_closes=sessions(), benchmark='SPY')
    assert [c[0] for c in provider.calls] == [('SPY',)] * 3


def test_empty_batch_is_retried_with_doubling_backoff():
    provider = Provider(ConnectionError('reset'), pd.DataFrame(), reply({'AAPL': ohlcv(), 'MU': ohlcv()}))
    out, waits = fetch(provider, ['AAPL', 'MU'])
    assert set(out) == {'AAPL', 'MU'} and len(provider.calls) == 3 and waits == [20, 40]


def test_retries_are_bounded_and_the_run_moves_on():
    provider = Provider(RuntimeError('429'), reply({'SPY': ohlcv()}), RuntimeError('429'), RuntimeError('429'))
    out, waits = fetch(provider, ['AAPL', 'MU', 'SPY'])
    assert set(out) == {'SPY'} and len(provider.calls) == 4
    assert waits == [1.0, 20, 40]                              # all first passes, then two backoffs


def sessions():
    return gates.completed_sessions('2025-12-01T00:00:00Z')


def lower(frame):
    return frame.rename(columns=str.lower)


def test_session_bars_stamps_exchange_closes_including_the_early_close():
    d = prices.session_bars(lower(ohlcv()), sessions())
    assert [t.isoformat() for t in d.index] == ['2025-11-25T21:00:00+00:00', '2025-11-26T21:00:00+00:00',
                                               '2025-11-28T18:00:00+00:00']  # day after Thanksgiving closes 13:00 ET
    assert list(d.columns) == prices.FIELDS and d.close.iloc[-1] == 10.0
    assert len(prices.session_bars(lower(ohlcv()).iloc[-1:], sessions())) == 1  # one bar is valid, just short


@pytest.mark.parametrize('dates', [
    pd.DatetimeIndex(['2025-11-26', '2025-11-27']),   # holiday
    pd.DatetimeIndex(['2025-11-28', '2025-11-29']),   # Saturday
    pd.DatetimeIndex(['2025-11-28', '2025-12-01']),   # session not yet completed at the cutoff
])
def test_session_bars_rejects_bars_outside_completed_sessions(dates):
    with pytest.raises(DataQualityError):
        prices.session_bars(lower(ohlcv(dates=dates)), sessions())


@pytest.mark.parametrize('column,value', [('volume', np.nan), ('close', np.nan), ('close', -1.0), ('volume', -5.0)])
def test_session_bars_rejects_missing_or_impossible_values(column, value):
    raw = lower(ohlcv())
    raw.iloc[1, raw.columns.get_loc(column)] = value
    with pytest.raises(DataQualityError):
        prices.session_bars(raw, sessions())


def test_adjustment_float_noise_is_snapped_but_real_inversions_are_rejected():
    raw = lower(ohlcv())
    raw['low'] = raw['close']
    raw.iloc[1, raw.columns.get_loc('low')] = 10.0 * (1 + 2e-16) + 2e-15   # low a few ulps above the close
    raw['high'] = raw['close']
    raw.iloc[2, raw.columns.get_loc('high')] = 10.0 - 2e-15                # high a few ulps below the close
    assert raw.low.iloc[1] > raw.close.iloc[1] and raw.high.iloc[2] < raw.close.iloc[2]
    d = prices.session_bars(raw, sessions())
    assert d.low.iloc[1] == d.close.iloc[1] and d.high.iloc[2] == d.close.iloc[2]
    raw.iloc[1, raw.columns.get_loc('low')] = 10.01                        # a cent above the close is bad data
    with pytest.raises(DataQualityError):
        prices.session_bars(raw, sessions())


def test_closes_round_trip_exactly_with_gaps_and_awkward_symbols(tmp_path):
    closes = gates.completed_sessions(pd.Timestamp('2026-11-27T23:00:00Z'))
    days = list(closes.iloc[-4:])                             # session closes (UTC) of 23, 24, 25 and 27 November; the 26th is a holiday
    def bars(values, stamps):
        return pd.DataFrame({'close': values}, index=pd.DatetimeIndex(stamps))
    path = tmp_path / 'deep' / 'closes.csv.gz'
    prices.write_closes(path, {'NA': bars([0.1 + 0.2, 1 / 3, 7.0, 2e-5], days), 'TRUE': bars([5.0, 6.0], days[1:3]),
                               'BRK.B': bars([500.25], days[-1:])})
    frame = prices.read_closes(path)
    assert list(frame.index) == ['2026-11-23', '2026-11-24', '2026-11-25', '2026-11-27'] and list(frame.columns) == ['NA', 'TRUE', 'BRK.B']
    assert frame['NA'].tolist() == [0.1 + 0.2, 1 / 3, 7.0, 2e-5]                    # the same floats, not rounded text
    assert frame['TRUE'].isna().tolist() == [True, False, False, True] and frame.loc['2026-11-27', 'BRK.B'] == 500.25
    assert frame['BRK.B'].isna().sum() == 3 and [p.name for p in path.parent.iterdir()] == ['closes.csv.gz']
