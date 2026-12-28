"""Coupling indicator c(tau) from the hand joint readings (Section S.III).

c(tau) = 1[h_L > h_bar and h_R > h_bar], h_bar = 0.8, followed by the removal
of switching intervals shorter than 0.3 s. Each maximal run with c = 1 is a
coupling interval; its first step tau_0 is the deformation reference.

The normalized closure of a hand is the median, over the joints that move
substantially in the pinch gesture, of (x - open) / (pinch - open), clipped to
[0, 1]. The default pinch posture is the hand_cmd of the grasp gesture; pass
another posture if your hands differ.
"""
import numpy as np

DEFAULT_PINCH = [100.0, 15.0, 65.0, 95.0, 95.0, 95.0]
DEFAULT_OPEN = [0.0] * 6


def closure_from_hand_state(hand_state, pinch=DEFAULT_PINCH, open_=DEFAULT_OPEN, min_range=30.0):
    """hand_state: (T, 12) left 6 + right 6. Returns (h_L, h_R), each (T,)."""
    hs = np.asarray(hand_state, dtype=np.float64)
    pinch = np.asarray(pinch, dtype=np.float64)
    open_ = np.asarray(open_, dtype=np.float64)
    rng = pinch - open_
    sel = np.abs(rng) >= min_range
    out = []
    for side in (slice(0, 6), slice(6, 12)):
        x = (hs[:, side][:, sel] - open_[sel]) / rng[sel]
        out.append(np.median(np.clip(x, 0.0, 1.0), axis=1))
    return out[0], out[1]


def remove_short_runs(c, min_len):
    """Remove runs (of either value) shorter than min_len steps by assigning
    them to the preceding run; repeated until no short run is left."""
    c = np.asarray(c, dtype=np.int8).copy()
    if len(c) == 0 or min_len <= 1:
        return c
    changed = True
    while changed:
        changed = False
        starts = np.flatnonzero(np.diff(np.r_[-1, c]) != 0)
        ends = np.r_[starts[1:], len(c)]
        for s, e in zip(starts, ends):
            if e - s < min_len and len(starts) > 1:
                fill = c[s - 1] if s > 0 else c[e]
                if c[s] != fill:
                    c[s:e] = fill
                    changed = True
                    break
    return c


def coupling_indicator(hand_state, dt=0.02, h_bar=0.8, min_switch_s=0.3, **kw):
    hl, hr = closure_from_hand_state(hand_state, **kw)
    raw = ((hl > h_bar) & (hr > h_bar)).astype(np.int8)
    return remove_short_runs(raw, int(round(min_switch_s / dt))), hl, hr


def coupling_intervals(c):
    """List of (tau_0, tau_end_exclusive) for the runs with c = 1."""
    c = np.asarray(c).astype(np.int8)
    d = np.diff(np.r_[0, c, 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


class CouplingDebouncer:
    """Causal counterpart of ``remove_short_runs`` for deployment.

    The state changes only after the raw indicator has kept the new value for
    ``min_len`` consecutive steps, so switches shorter than ``min_switch_s`` are
    ignored. Being causal, it reports a true switch ``min_len - 1`` steps late.
    """

    def __init__(self, dt=0.02, min_switch_s=0.3):
        self.min_len = max(1, int(round(min_switch_s / dt)))
        self.state = 0.0
        self.count = 0

    def update(self, raw):
        raw = float(raw > 0.5)
        self.count = self.count + 1 if raw != self.state else 0
        if self.count >= self.min_len:
            self.state, self.count = raw, 0
        return self.state
