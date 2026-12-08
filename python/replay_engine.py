r"""Python binding of the replay engine (ctypes, numpy only).

Two ways to use it:

  * a strategy compiled in Rust on top of the engine crate: `Library(path).replay("entry_name", params, arrays)`;
  * a strategy written in Python: subclass `Strategy`, then `run(strategy, params, arrays)`. Same venue mechanics,
    one Python call per decision, so it is slow; it is for getting a decision law right before porting it.

`params` is a dict of scalar settings (numbers and flags), `arrays` a dict of numpy arrays; both sides agree on names
only. Engine settings are `DEFAULTS` below, market arrays are read in `Feed::from_args` of `src/engine.rs`. Fills come back per venue as tuples
`(t_ms, side, price, size, "through" | "queue")`, counters as a dict.

Sides: k = 0 YES bid, 1 NO bid. Venues: v = 0 (`pf`), 1 (`pm`).
"""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_pd, _pi, _pb = C.POINTER(C.c_double), C.POINTER(C.c_int64), C.POINTER(C.c_uint8)
_CB = C.CFUNCTYPE(C.c_int32, C.c_int64, C.c_int64, C.c_int64, C.c_int64, C.c_double)
_HOW = ("through", "queue", "taker_hedge", "taker_arb", "taker_pair")


class _Call(C.Structure):  # `Call` of src/args.rs, same field order
    _fields_ = [
        ("n_params", C.c_int64), ("param_names", C.c_char_p), ("param_names_len", C.c_int64), ("param_vals", _pd),
        ("n_arrays", C.c_int64), ("array_names", C.c_char_p), ("array_names_len", C.c_int64),
        ("array_ptrs", C.POINTER(C.c_void_p)), ("array_lens", _pi), ("array_kinds", _pi),
        ("callback", _CB), ("err", C.c_char_p), ("err_cap", C.c_int64),
    ]


# Decision trace, for comparing two strategies decision by decision: set TRACE_CAP > 0 and the next replay leaves
# its side decisions in LAST_TRACE as rows `[t, v, k, code, px, size]` (code 0 keep, 1 cancel, 2 re-price, 3 place).
TRACE_CAP = 0
LAST_TRACE = None


def lib_file(directory, name: str) -> str:
    """Path of the built library `name` in `directory`, as this platform names it."""
    f = f"{name}.dll" if sys.platform == "win32" else f"lib{name}.dylib" if sys.platform == "darwin" else f"lib{name}.so"
    return str(Path(directory) / f)


def _native(a):
    """Contiguous f64 / i64 / u8 view or copy of `a`, and its element kind."""
    a = np.asarray(a)
    if a.dtype == np.bool_ or a.dtype == np.uint8:
        return np.ascontiguousarray(a, dtype=np.uint8), 2
    if a.dtype.kind in "iu":
        return np.ascontiguousarray(a, dtype=np.int64), 1
    return np.ascontiguousarray(a, dtype=np.float64), 0


class Library:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: build it with `cargo build --release`")
        self._dll = C.CDLL(path)
        self._fns = {}

    def replay(self, entry: str, params: dict, arrays: dict, callback=None):
        """Replay one round: `(venue 0 fills, venue 1 fills, counters)`. Arrays that are `None` are left out."""
        global LAST_TRACE
        fn = self._fns.get(entry)
        if fn is None:
            fn = self._fns[entry] = getattr(self._dll, entry)
            fn.argtypes, fn.restype = [C.POINTER(_Call)], C.c_int32

        fills = {}
        out = {"n_fills": np.zeros(2, np.int64), "stat": np.zeros(64), "stat_names": np.zeros(2048, np.uint8)}
        for pre, prints in (("pf", arrays.get("pf_pt")), ("pm", arrays.get("pm_tt"))):
            cap = max(1, (0 if prints is None else len(prints)) + 8192)  # maker prints + taker IOC fills
            fills[pre] = [np.empty(cap, dt) for dt in (np.int64, np.int64, np.float64, np.float64, np.int64)]
            out.update(zip((f"o_{pre}_{n}" for n in ("t", "k", "px", "f", "how")), fills[pre]))
        if TRACE_CAP > 0:
            out["trace"], out["n_trace"] = np.zeros((TRACE_CAP, 6)), np.zeros(1, np.int64)

        names, held, kinds = [], [], []
        for name, a in (*arrays.items(), *out.items()):
            if a is not None:
                a, kind = _native(a)
                names.append(name); held.append(a); kinds.append(kind)
        n = len(held)
        pn, an = "\n".join(params).encode(), "\n".join(names).encode()
        pv = np.fromiter(map(float, params.values()), np.float64, len(params))
        lens, kinds = np.array([a.size for a in held], np.int64), np.array(kinds, np.int64)
        err = C.create_string_buffer(512)
        c = _Call(len(params), pn, len(pn), pv.ctypes.data_as(_pd), n, an, len(an),
                  (C.c_void_p * n)(*(a.ctypes.data for a in held)), lens.ctypes.data_as(_pi),
                  kinds.ctypes.data_as(_pi), callback or _CB(), C.cast(err, C.c_char_p), len(err))
        if fn(C.byref(c)) != 0:
            raise RuntimeError(f"{entry}: {err.value.decode(errors='replace')}")

        if TRACE_CAP > 0:
            LAST_TRACE = out["trace"][: min(int(out["n_trace"][0]), TRACE_CAP)]
        stat = {}
        for j, name in enumerate(out["stat_names"].tobytes().split(b"\0", 1)[0].decode().split("\n")):
            stat[name[:-2] if name.endswith(":f") else name] = (
                float(out["stat"][j]) if name.endswith(":f") else int(out["stat"][j]))
        res = []
        for pre, nf in zip(("pf", "pm"), out["n_fills"].tolist()):
            t, k, px, f, how = (a[:nf].tolist() for a in fills[pre])
            res.append([(t[j], k[j], px[j], f[j], _HOW[how[j]]) for j in range(nf)])
        return res[0], res[1], stat


# ---- strategies written in Python --------------------------------------------------------------------------------
N_VIEW = 53
MAX_WAKES = 8
KEEP = None


def cancel(must_go: bool = True):
    """Pull the resting quote. `must_go=False` is a re-price, which waits while the order budget is empty."""
    return ("cancel", must_go)


def place(px: float, size: float):
    """Post a bid (only when nothing rests on this side)."""
    return ("place", px, size)


class View:
    """Engine state as the strategy sees it at a decision; arrays are `[venue, side]` unless noted. Read-only except
    `hold` (no quoting on that side before that time; the engine wakes the venue when an order lands inside it)."""

    def __init__(self, hi_t: int):
        b = self.buf = np.zeros(N_VIEW, dtype=np.float64)
        blk = lambda j: b[4 * j: 4 * j + 4].reshape(2, 2)  # noqa: E731
        # resting?, order in flight?, resting bid, its remaining size, queue ahead, size it was posted with,
        # shares held, cash paid for them, hold-until time, resting? as the other venue sees it
        self.rest, self.infl, self.b, self.s, self.a = blk(0), blk(1), blk(2), blk(3), blk(4)
        self.q0, self.pos, self.cost, self.hold, self.rest_seen = blk(5), blk(6), blk(7), blk(8), blk(9)
        # per venue: cash spent, signed YES net as the OTHER venue sees it, latest book row, round-trip EWMA,
        # slowest of the last 8 round trips, orders in flight
        self.spent, self.net_seen, self.cur = b[40:42], b[42:44], b[44:46]
        self.lat_ewma, self.rtt_p95, self.in_flight = b[46:48], b[48:50], b[50:52]
        self._wk = np.zeros(1 + 2 * MAX_WAKES, dtype=np.float64)
        self._hi_t = hi_t

    @property
    def bud_tok(self) -> float:
        return float(self.buf[52])

    def wake(self, v: int, t: int) -> None:
        """Ask for a decision of venue `v` at `t` (once per time; nothing after the quoting window)."""
        n = int(self._wk[0])
        if t <= self._hi_t and n < MAX_WAKES:
            self._wk[1 + 2 * n] = v
            self._wk[2 + 2 * n] = t
            self._wk[0] = n + 1


class Strategy:
    """Base class. `bind` gets the round once (`ctx.p` settings, `ctx.a` arrays); `stats` is merged into the
    returned counters."""

    def bind(self, ctx) -> None:
        self.ctx = ctx
        self.stats = {}

    def begin(self, e: View, v: int, t: int) -> None:
        """Once per venue decision, before the sides."""

    def side(self, e: View, v: int, k: int, t: int):
        """Once per side with nothing in flight: `KEEP`, `cancel(...)` or `place(px, size)`."""
        return KEEP

    def on_net(self, e: View, frm: int, delta: float) -> None:
        """Venue `frm`'s fill (signed YES shares) has just become visible at the other venue."""


# Settings of the engine with neutral values: fixed latencies, no order budget, no fair-value filter. `lo_t` and
# `hi_t` (the quoting window, ms) have no default.
DEFAULTS = dict(
    tick=0.01, min_size=1.0, max_fair_spr=1.0, mid_lo=0.0, use_pf=1, use_pm=1, pf_q_cut=1.0, pm_q_cut=1.0,
    pf_replace_ms=0, pm_replace_ms=0, pf_resched=1, pm_resched=1, pf_relay_rest=0, pm_relay_rest=0, pf_bound=0,
    use_bud=0, bud_rate=1.0, bud_cap=1.0, bud_floor=0.0, bud_batch=0.0,
    lat_heavy=0, pf_scalar=50, pm_scalar=50, sync_scalar=100, hol=0, pf_c_hedge=0, pm_c_hedge=0, t_ref=0,
    pf_base=0.0, pm_scale=1.0, sync_base=0.0, sync_jit=0.0, q_sh=0.0, bn_sh=0.0, use_mv=0, mv_bp=0.0,
)

_engine = None


def engine() -> Library:
    """The engine's own library: `REPLAY_ENGINE_LIB`, else `target/release/` next to this package."""
    global _engine
    if _engine is None:
        _engine = Library(os.environ.get("REPLAY_ENGINE_LIB")
                          or lib_file(Path(__file__).resolve().parent.parent / "target" / "release", "replay_engine"))
    return _engine


def run(strategy: Strategy, params: dict, arrays: dict):
    """Replay one round with a Python strategy: `(venue 0 fills, venue 1 fills, counters)`."""
    strategy.bind(SimpleNamespace(p=params, a=arrays))
    e = View(int(params["hi_t"]))
    act = np.zeros(3, dtype=np.float64)
    raised = []

    def _cb(what, v, k, t, x):
        try:
            if what == 1:
                a = strategy.side(e, v, k, t)
                if a is None:
                    act[0] = 0.0
                elif a[0] == "place":
                    act[0], act[1], act[2] = 3.0, a[1], a[2]
                else:
                    act[0] = 1.0 if a[1] else 2.0
            elif what == 0:
                strategy.begin(e, v, t)
            else:
                strategy.on_net(e, v, x)
            return 0
        except BaseException as ex:  # noqa: BLE001 - carried across the C boundary and re-raised below
            raised.append(ex)
            return 1

    try:
        pf, pm, stat = engine().replay("replay_py", params, {**arrays, "view": e.buf, "act": act, "wakes": e._wk},
                                       _CB(_cb))
    except RuntimeError:
        if raised:
            raise raised[0] from None
        raise
    stat.update(strategy.stats)
    return pf, pm, stat
