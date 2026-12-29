r"""Python binding of the replay engine (ctypes, numpy only).

Two ways to use it:

  * a strategy compiled in Rust on top of the engine crate: `Library(path).replay("entry_name", params, arrays)`;
  * a strategy written in Python: subclass `Strategy`, then `run(strategy, params, arrays)`. Same venue mechanics,
    one Python call per decision, so it is slow; it is for getting a decision law right before porting it.

`params` is a dict of scalar settings (numbers and flags), `arrays` a dict of numpy arrays; both sides agree on names
only. Engine settings are `DEFAULTS` below, market arrays are read in `Feed::from_args` of `src/feed.rs`: books and
prints with the venue's own time stamps, the engine adds what each site sees late. Fills come back per venue as tuples
`(t_ms, side, price, size, how)` (`how` one of `_HOW`; the price holds taker fees), counters as a dict.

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
_HOW = ("through", "queue", "taker_hedge", "taker_arb", "taker_pair", "taker_sell_tp")


class _Call(C.Structure):  # `Call` of src/args.rs, same field order
    _fields_ = [
        ("n_params", C.c_int64), ("param_names", C.c_char_p), ("param_names_len", C.c_int64), ("param_vals", _pd),
        ("n_arrays", C.c_int64), ("array_names", C.c_char_p), ("array_names_len", C.c_int64),
        ("array_ptrs", C.POINTER(C.c_void_p)), ("array_lens", _pi), ("array_kinds", _pi),
        ("callback", _CB), ("err", C.c_char_p), ("err_cap", C.c_int64),
    ]


# Decision trace, for comparing two strategies decision by decision: set TRACE_CAP > 0 and the next replay leaves
# its side decisions in LAST_TRACE as rows `[t, v, k, code, px, size]` (code 0 keep, 1 cancel, 2 re-price, 3 place, 4 sale).
TRACE_CAP = 0
LAST_TRACE = None


def lib_file(directory, name: str) -> str:
    """Path of the built library `name` in `directory`, as this platform names it."""
    f = f"{name}.dll" if sys.platform == "win32" else f"lib{name}.dylib" if sys.platform == "darwin" else f"lib{name}.so"
    return str(Path(directory) / f)


_KIND = {np.dtype(np.float64): 0, np.dtype(np.int64): 1, np.dtype(np.uint8): 2}


def native(a) -> np.ndarray:
    """`a` in the engine's terms: contiguous, aligned f64, i64 or (for flags) u8; `a` itself when it already is."""
    a = np.asarray(a)
    dt = np.uint8 if a.dtype.kind == "b" or a.dtype == np.uint8 else np.int64 if a.dtype.kind in "iu" else np.float64
    return np.require(a, dt, ("C", "A"))


def threads() -> int:
    """Cores to use: `REPLAY_THREADS` when positive, else the ones this process may run on (from Python 3.13 on, all
    processor groups on Windows; before, the 64 of one group at most)."""
    n = int(os.environ.get("REPLAY_THREADS") or 0)
    if n > 0:
        return n
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


TAKER_ROOM = 2048       # fill slots per venue beyond one per print; a round that needs more is run again with plenty


_OUT = ("n_fills", "stat", "stat_names", *(f"o_{v}_{x}" for v in ("pf", "pm") for x in ("t", "k", "px", "f", "how")))
_OUT_KINDS = (1, 0, 2) + (1, 1, 0, 0, 1) * 2
_N_STAT, _N_STAT_NAMES = 128, 4096
_KEYS: dict = {}


def _keys(names: tuple, extra: tuple = ()) -> bytes:
    """`names` (and `extra`) joined by newlines, encoded; the same few key sets come back call after call."""
    got = _KEYS.get(names)
    if got is None:
        got = _KEYS[names] = "\n".join(names + extra).encode()
    return got


def _len(a) -> int:
    return 0 if a is None else len(a)


class _Calls:
    """Calls ready for the engine. An input array object is converted once per batch, however many calls share it
    (the rounds' arrays are shared by every configuration replayed on them); the outputs of all calls are slices of a
    few blocks allocated once per batch."""

    def __init__(self, jobs, room: int = 0, trace: int = 0):
        n = self.n = len(jobs)
        room = room or TAKER_ROOM
        caps = [(_len(a.get("pf_pt")) + room, _len(a.get("pm_tt")) + room) for _, a in jobs]
        self.off = np.cumsum([0] + [c0 + c1 for c0, c1 in caps])
        tot = int(self.off[-1])
        self.fills = [np.empty(tot, dt) for dt in (np.int64, np.int64, np.float64, np.float64, np.int64)]
        self.n_fills, self.stat = np.zeros(2 * n, np.int64), np.zeros(_N_STAT * n)
        self.stat_names = np.zeros(_N_STAT_NAMES * n, np.uint8)
        fb = [x.ctypes.data for x in self.fills]
        nfb, stb, snb = self.n_fills.ctypes.data, self.stat.ctypes.data, self.stat_names.ctypes.data
        self.caps = caps
        self.calls = (_Call * max(n, 1))()
        self.errs = C.create_string_buffer(512 * max(n, 1))
        ptrs, lens, kinds, starts, keep, seen = [], [], [], [], [], {}
        for j, (params, arrays) in enumerate(jobs):
            starts.append(len(ptrs))
            names = []
            for name, a in arrays.items():
                if a is None:
                    continue
                m = seen.get(id(a))
                if m is None:
                    x = native(a)
                    m = seen[id(a)] = (x.ctypes.data, x.size, _KIND[x.dtype])
                    keep += (a, x)  # `a` too: its id must not be reused while the batch lives
                names.append(name)
                ptrs.append(m[0]); lens.append(m[1]); kinds.append(m[2])
            o, (c0, c1) = int(self.off[j]), caps[j]
            ptrs += (nfb + 16 * j, stb + 8 * _N_STAT * j, snb + _N_STAT_NAMES * j,
                     *(p + 8 * o for p in fb), *(p + 8 * (o + c0) for p in fb))
            lens += (2, _N_STAT, _N_STAT_NAMES, c0, c0, c0, c0, c0, c1, c1, c1, c1, c1)
            kinds += _OUT_KINDS
            an, pn = _keys(tuple(names), _OUT), _keys(tuple(params))
            pv = np.array(list(params.values()), np.float64)
            keep += (pv,)
            self.calls[j] = _Call(len(params), pn, len(pn), pv.ctypes.data_as(_pd), len(names) + len(_OUT), an, len(an),
                                  None, None, None, _CB(), C.cast(C.byref(self.errs, 512 * j), C.c_char_p), 512)
        self.ptrs, self.lens, self.kinds = (np.array(x, np.int64) for x in (ptrs, lens, kinds))
        pb, lb, kb = (x.ctypes.data for x in (self.ptrs, self.lens, self.kinds))
        for j, st in enumerate(starts):
            c = self.calls[j]
            c.array_ptrs = C.cast(pb + 8 * st, C.POINTER(C.c_void_p))
            c.array_lens, c.array_kinds = C.cast(lb + 8 * st, _pi), C.cast(kb + 8 * st, _pi)
        self._keep = keep
        if trace:
            raise ValueError("a decision trace is for one replay at a time")

    def result(self, j: int):
        """`(venue 0 fills, venue 1 fills, counters)` of call `j`, or an exception (`OverflowError`: out of fill slots)."""
        msg = self.errs.raw[512 * j: 512 * j + 512].split(b"\0", 1)[0]
        if msg:
            text = msg.decode(errors="replace")
            return OverflowError(text) if "too small" in text and "`o_p" in text else RuntimeError(text)
        raw = self.stat_names[_N_STAT_NAMES * j: _N_STAT_NAMES * (j + 1)].tobytes().split(b"\0", 1)[0]
        vals = self.stat[_N_STAT * j: _N_STAT * (j + 1)].tolist()
        stat = {name: (vals[i] if f else int(vals[i])) for i, (name, f) in enumerate(_stat_names(raw))}
        res, o = [], int(self.off[j])
        for v, nf in enumerate(self.n_fills[2 * j: 2 * j + 2].tolist()):
            t, k, px, q, how = (x[o: o + nf].tolist() for x in self.fills)
            res.append([(t[i], k[i], px[i], q[i], _HOW[how[i]]) for i in range(nf)])
            o += self.caps[j][0]
        return res[0], res[1], stat


_NAMES: dict = {}


def _stat_names(raw: bytes):
    got = _NAMES.get(raw)
    if got is None:
        got = _NAMES[raw] = [(n[:-2], True) if n.endswith(":f") else (n, False) for n in raw.decode().split("\n")]
    return got


class Library:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: build it with `cargo build --release`")
        self.path = str(Path(path).resolve())
        self._dll = C.CDLL(path)
        self._fns = {}
        self._schema_hashes: dict[str, int] = {}

    def schema_hash(self, symbol: str) -> int:
        """Calls a zero-arg `extern "C" fn() -> u64` ABI parameter schema fingerprint exported by the library."""
        got = self._schema_hashes.get(symbol)
        if got is None:
            try:
                fn = getattr(self._dll, symbol)
            except AttributeError as ex:
                raise RuntimeError(
                    f"{self.path} is stale (missing `{symbol}`); rebuild with `cargo build --release`"
                ) from ex
            fn.argtypes = []
            fn.restype = C.c_uint64
            got = self._schema_hashes[symbol] = int(fn())
        return got

    def _fn(self, name: str, many: bool):
        fn = self._fns.get(name)
        if fn is None:
            fn = self._fns[name] = getattr(self._dll, name)
            fn.argtypes = [C.POINTER(_Call), C.c_int64, C.c_int64] if many else [C.POINTER(_Call)]
            fn.restype = C.c_int64 if many else C.c_int32
        return fn

    def replay(self, entry: str, params: dict, arrays: dict, callback=None, room: int = 0):
        """Replay one round: `(venue 0 fills, venue 1 fills, counters)`. Arrays that are `None` are left out."""
        global LAST_TRACE
        if TRACE_CAP > 0:
            tr = {"trace": np.zeros((TRACE_CAP, 6)), "n_trace": np.zeros(1, np.int64)}
            arrays = {**arrays, **tr}
        b = _Calls([(params, arrays)], room)
        if callback is not None:
            b.calls[0].callback = callback
        self._fn(entry, False)(b.calls)
        r = b.result(0)
        room = room or TAKER_ROOM
        if isinstance(r, OverflowError) and callback is None and room < 1 << 20:
            return self.replay(entry, params, arrays, None, room * 32)
        if isinstance(r, Exception):
            raise RuntimeError(f"{entry}: {r}")
        if TRACE_CAP > 0:
            LAST_TRACE = tr["trace"][: int(tr["n_trace"][0])]
        return r

    def replay_many(self, entry: str, jobs, n_threads: int = 0, chunk: int = 0, then=None) -> list:
        """Replays `jobs`, an iterable of `(params, arrays)` (a generator is fine: it is drawn one chunk at a time), on
        `n_threads` cores (0: `threads()`) through the strategy's `<entry>_many`. Returns the results in order, or
        `then(i, result)` of them. The engine's own threads take the calls one by one; meanwhile Python makes and marshals
        the next chunk and reads (and `then`s) the last one, so it stays off the critical path."""
        from concurrent.futures import ThreadPoolExecutor
        from itertools import islice

        fn = self._fn(entry + "_many", True)
        n_threads = n_threads or threads()
        chunk = chunk or 8 * n_threads
        it, out = iter(jobs), []

        def collect(part, b, fut):
            fut.result()
            for j in range(b.n):
                r = b.result(j)
                if isinstance(r, OverflowError):
                    r = self.replay(entry, *part[j], room=TAKER_ROOM * 32)
                elif isinstance(r, Exception):
                    raise RuntimeError(f"{entry}, job {len(out)}: {r}")
                out.append(then(len(out), r) if then else r)

        with ThreadPoolExecutor(1) as ex:
            prev = None
            while part := list(islice(it, chunk)):
                b = _Calls(part)
                fut = ex.submit(fn, b.calls, b.n, n_threads)
                if prev:
                    collect(*prev)
                prev = (part, b, fut)
            if prev:
                collect(*prev)
        return out


# ---- strategies written in Python --------------------------------------------------------------------------------
N_VIEW = 25
MAX_WAKES = 8
KEEP = None


def cancel(must_go: bool = True):
    """Pull the resting quote. `must_go=False` is a re-price, which waits while the order budget is empty."""
    return ("cancel", must_go)


def place(px: float, size: float):
    """Post a bid (only when nothing rests on this side)."""
    return ("place", px, size)


def sell(px: float, size: float):
    """Post a sale of settled token `1 - k` at `1 - px` (only when nothing rests on this side)."""
    return ("sell", px, size)


class View:
    """What the deciding desk knows at a decision: its own venue's state, and what the other site has told it. Nothing
    else of the other venue: its desk sits at another site. Pairs are `[side]`. Read-only except `hold`."""

    def __init__(self, hi_t: int):
        b = self.buf = np.zeros(N_VIEW, dtype=np.float64)
        # own venue: resting?, order in flight?, resting bid, its remaining size, size it was posted with, shares held,
        # cash paid for them, no quoting before this time (an order that lands inside it wakes the venue)
        self.rest, self.infl, self.b, self.s, self.q0 = b[0:2], b[2:4], b[4:6], b[6:8], b[8:10]
        self.pos, self.cost, self.hold = b[10:12], b[12:14], b[14:16]
        # the other venue's resting flags as told; per venue `[v]`: the latest book row this site has (NaN: none yet,
        # so that using it as an index fails instead of reading the last row)
        self.peer_rest, self.row = b[16:18], b[18:20]
        self._wk = np.zeros(1 + MAX_WAKES, dtype=np.float64)
        self._hi_t = hi_t

    @property
    def peer_net(self) -> float:
        """The other venue's signed YES net, as far as its site has told this one."""
        return float(self.buf[20])

    @property
    def lat_ewma(self) -> float:
        """Moving average of the venue's round trips, ms."""
        return float(self.buf[21])

    @property
    def rtt_max(self) -> float:
        """The slowest of the venue's last 8 round trips, ms."""
        return float(self.buf[22])

    @property
    def in_flight(self) -> int:
        return int(self.buf[23])

    @property
    def bud_tok(self) -> float:
        """Orders left in the budget (infinite on venue 1, which has none)."""
        return float(self.buf[24])

    def wake(self, t: int) -> None:
        """Ask for another decision of this desk at `t` (nothing from the end of the quoting window on)."""
        n = int(self._wk[0])
        if t < self._hi_t:
            if n >= MAX_WAKES:
                raise RuntimeError(f"more than {MAX_WAKES} wake-ups asked for in one decision")
            self._wk[1 + n] = t
            self._wk[0] = n + 1


class Strategy:
    """Base class. `bind` gets the round once (`ctx.p` settings, `ctx.a` arrays); `stats` is merged into the
    returned counters."""

    def bind(self, ctx) -> None:
        self.ctx = ctx
        self.stats = {}

    def wakes(self, v: int):
        """Times at which venue `v` should decide besides the engine's own triggers (its touch or the fair value
        moved, a fill became known, an order landed): when its site learns of a signal, say."""
        return ()

    def begin(self, e: View, v: int, t: int) -> None:
        """Once per venue decision, before the sides."""

    def side(self, e: View, v: int, k: int, t: int):
        """Once per side with nothing in flight: `KEEP`, `cancel(...)`, `place(px, size)` or `sell(px, size)`."""
        return KEEP

    def on_net(self, frm: int, delta: float) -> None:
        """Venue `frm`'s fill (signed YES shares) has just become visible at the other venue."""


# Settings of the engine with neutral values: every site sees everything at once, fixed latencies, no order budget, no
# cash limit, no fair-value filter. `lo_t` and `hi_t` (the quoting window, ms) have no default.
#   pf_local_see / pm_see      how late Tokyo sees venue 0 / venue 1; pf_see / pm_local_see the same for Dublin
#   *_taker_hold               how long the venue holds a crossing order before it matches
#   *_cash, *_settle_ms        cash per venue (0 = unlimited), time until bought shares can be sold and proceeds spent
DEFAULTS = dict(
    tick=0.01, min_size=1.0, max_fair_spr=1.0, mid_lo=0.0, use_pf=1, use_pm=1, pf_q_cut=1.0, pm_q_cut=1.0,
    pf_local_see=0, pm_see=0, pf_see=0, pm_local_see=0, pf_taker_hold=0, pm_taker_hold=0, pm_fee_rate=0.07,
    pf_cash=0.0, pm_cash=0.0, pf_settle_ms=0, pm_settle_ms=0,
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
    arrays = dict(arrays)
    for v, name in enumerate(("pf_dec_t", "pm_dec_t")):
        asked = [np.asarray(x, np.int64) for x in (arrays.get(name), strategy.wakes(v)) if x is not None]
        arrays[name] = np.concatenate(asked)
    e = View(int(params["hi_t"]))
    act = np.zeros(3, dtype=np.float64)
    raised = []

    def _cb(what, v, k, t, x):
        try:
            if what == 1:
                a = strategy.side(e, v, k, t)
                if a is None:
                    act[0] = 0.0
                elif a[0] in ("place", "sell"):
                    act[0], act[1], act[2] = 3.0 if a[0] == "place" else 4.0, a[1], a[2]
                elif a[0] == "cancel":
                    act[0] = 1.0 if a[1] else 2.0
                else:
                    raise ValueError(f"`side` returned {a!r}: use KEEP, cancel(), place() or sell()")
            elif what == 0:
                strategy.begin(e, v, t)
            else:
                strategy.on_net(v, x)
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
