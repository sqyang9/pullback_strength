"""Strict price band and daily observation state for one breakout anchor."""
from decimal import Decimal, ROUND_CEILING


def price_band(pivot, breakout_close):
    # Exchange prices are quoted in cents. The lower bound is inclusive and
    # both upper bounds are strict. Keep candidates with exactly one valid tick.
    p = Decimal(str(pivot))
    c = Decimal(str(breakout_close))
    tick = Decimal('0.01')
    low = (p / Decimal('.97')).quantize(tick, rounding=ROUND_CEILING)
    high = min(c, p / Decimal('.95')).quantize(tick, rounding=ROUND_CEILING) - tick
    return float(low), float(high)


def observation_state(row):
    if row.get('bad_window'):
        return '行情跳变'
    if row.get('first_confirmed') and row['first_confirmed'] != row['d1']:
        return '此前已确认'
    if row['ok']:
        return '当日首次确认'
    low, high = price_band(row['pivot'], row['close_t0'])
    if low > high:
        return '买价无交集'
    if row['days_wait'] >= 25:
        return '观察期已满'
    return '等待确认'
