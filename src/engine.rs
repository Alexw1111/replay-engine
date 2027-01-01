//! The venues and the wire, nothing that is a strategy: books, queue-position fills, latency, orders in flight, the
//! order budget, cash, and what each desk knows at which moment.
//!
//! Sides: k = 0 YES bid, 1 NO bid. Selling NO at `1 - b` is the YES bid at `b`, so a sale is an order on the side it
//! competes with. Venues: v = 0 (`pf` in names) and 1 (`pm`); each is traded from its own site (0 Tokyo, 1 Dublin).
//! Venue 1's YES mid is the fair value both quote around, and only venue 0 has an order budget.
//!
//! Two states are kept apart. The venue's truth (`mkt`) is private: a fill changes it at once. The desk's knowledge is
//! what strategies read (`rest`, `s`, `pos`, ...): it changes when the news arrives. Latencies are round trips, so an
//! order takes effect when its answer is back, which is the late end of the truth.
//!
//! Order of things within one millisecond: book rows, prints, arrivals (orders, news), decisions. An order that lands
//! in the same millisecond as a print does not get that print, and a cancel does not escape it.

use crate::args::{Args, Res};
use crate::feed::{advance, sorted, Feed};
use crate::num::{interp, level_size, mn, mx, rnd, EPS};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Long before any time stamp.
pub const NEG: i64 = -1_000_000_000_000_000;
/// Slots of the latency uniforms, one per `SLOT_MS`, used cyclically.
pub const LAT_SLOTS: usize = 16384;
const SLOT_MS: i64 = 250;
/// Offset (in slots) of the draw behind a hedged second cancel.
const HEDGE_SLOTS: i64 = 7999;
/// Prints and book rows of venue 0 come from different clocks. Within this distance of a print, a book row may
/// already contain it.
const PRINT_TOL_MS: i64 = 1500;
/// The fair value is unusable once venue 1's book has been silent this long.
const FAIR_MAX_AGE_MS: i64 = 60_000;

/// How a fill came about (the `how` column).
pub const HOW_THROUGH: i64 = 0;
pub const HOW_QUEUE: i64 = 1;
pub const HOW_TAKER_HEDGE: i64 = 2;
pub const HOW_TAKER_ARB: i64 = 3;
pub const HOW_TAKER_PAIR: i64 = 4;
pub const HOW_TAKER_SELL_TP: i64 = 5;

/// Taker fee per share with configurable venue-1 rate: venue 0 `0.02 * min(p, 1-p)`, venue 1
/// `pm_fee_rate * p * (1-p)`, times `mult`.
#[inline(always)]
pub fn taker_fee_with(v: usize, px: f64, mult: f64, pm_fee_rate: f64) -> f64 {
    if v == 0 {
        0.02 * mn(px, 1.0 - px) * mult
    } else {
        pm_fee_rate * px * (1.0 - px) * mult
    }
}

/// Taker fee per share: venue 0 `0.02 * min(p, 1-p)`, venue 1 `0.07 * p * (1-p)`, times `mult`.
#[inline(always)]
pub fn taker_fee(v: usize, px: f64, mult: f64) -> f64 {
    taker_fee_with(v, px, mult, 0.07)
}

/// Whole hundredths of a share.
#[inline(always)]
pub fn floor_shares(x: f64) -> f64 {
    (x * 100.0 + 1e-9).floor() / 100.0
}

/// What a strategy wants for one side of one venue.
#[derive(Clone, Copy, Debug)]
pub enum Action {
    Keep,
    /// Pull the resting quote. `must_go = false` is a re-price, which waits when the order budget is empty.
    Cancel { must_go: bool },
    /// Post a post-only bid (only when nothing rests on this side).
    Place { px: f64, size: f64 },
    /// Post a post-only sale of settled token `1 - k` at `1 - px`.
    PlaceSell { px: f64, size: f64 },
}

/// An order that takes what it finds up to `limit` and drops the rest.
#[derive(Clone, Copy, Debug)]
pub struct Taker {
    /// highest price per share of token `k`; for a sale of token `1 - k`, one minus the lowest
    pub limit: f64,
    pub size: f64,
    /// `HOW_TAKER_*`, reported with the fill
    pub tag: i64,
    pub fee_mult: f64,
    /// share of the shown size that is really there
    pub depth_frac: f64,
    /// how long a level stays used up after we took from it
    pub deplete_ms: i64,
    pub sell: bool,
}

pub trait Strategy {
    /// When true, `run_engine` fails fast if the caller passed any parameter neither the engine nor strategy read.
    const STRICT_PARAMS: bool = false;
    /// Extra decision times of venue `v` (its touch, the fair value and own fills already wake it).
    fn wakes(&self, _v: usize, _out: &mut Vec<i64>) {}
    /// Once per venue decision, before the sides.
    fn begin(&mut self, c: &mut Core, v: usize, t: i64);
    /// Once per side that has nothing in flight.
    fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action;
    /// Venue `v`'s desk has just booked its own fill (`usd`: paid on buy, received on sell; `how`: `HOW_*`).
    fn on_fill(&mut self, _v: usize, _k: usize, _size: f64, _usd: f64, _sell: bool, _how: i64) {}
    /// Timestamped own-fill hook (`t` is exact booking timestamp `self.now`).
    #[allow(clippy::too_many_arguments)]
    fn on_fill_at(&mut self, _t: i64, v: usize, k: usize, size: f64, usd: f64, sell: bool, how: i64) {
        self.on_fill(v, k, size, usd, sell, how);
    }
    /// Venue `v`'s taker order (`sent` shares after `afford`) finished matching (`filled` shares may be 0).
    fn on_taker_done(&mut self, _v: usize, _k: usize, _sent: f64, _filled: f64, _how: i64) {}
    /// Venue `from`'s fill (signed YES shares) has just become known at the other venue.
    fn on_net(&mut self, _from: usize, _delta: f64) {}
    /// Venue `from`'s fill details (`k`, `size`, `usd`, `sell`) have just become known at the other site (`1 - from`).
    fn on_peer_fill(&mut self, _from: usize, _k: usize, _size: f64, _usd: f64, _sell: bool) {}
    /// Venue `from`'s fill details including exact arrival timestamp `t` and execution tag `how` (`HOW_*`).
    #[allow(clippy::too_many_arguments)]
    fn on_peer_fill_at(&mut self, _t: i64, from: usize, k: usize, size: f64, usd: f64, sell: bool, _how: i64) {
        self.on_peer_fill(from, k, size, usd, sell);
    }
}

/// Engine settings; `from_args` lists the parameter names.
#[derive(Clone, Copy)]
pub struct EP {
    pub tick: f64,
    pub min_size: f64,
    pub max_fair_spr: f64,
    pub mid_lo: f64,
    /// the quoting window: decisions from `lo_t` on, everything is cancelled at `hi_t`
    pub lo_t: i64,
    pub hi_t: i64,
    pub enabled: [bool; 2],
    /// `see[s][v]`: how late site `s` sees venue `v`
    see: [[i64; 2]; 2],
    /// how long a venue holds a crossing order before it matches
    taker_hold: [i64; 2],
    /// venue 1 taker fee coefficient in `pm_fee_rate * p * (1 - p)` (0.07 historical; 0.01 since 2026-11-21)
    pub pm_fee_rate: f64,
    /// share of a print's excess over the queue that reaches us
    q_cut: [f64; 2],
    replace_ms: [i64; 2],
    resched_after_cancel: [bool; 2],
    /// venue v's resting flags are relayed to the other venue
    relay_rest: [bool; 2],
    /// a shown size below the assumed queue caps the queue (venue 0)
    pf_bound: bool,
    /// cash per venue (0 = unlimited) and how long bought shares and sale proceeds take to settle
    cash: [f64; 2],
    settle_ms: [i64; 2],
    // venue 0's order budget (token bucket; cancels inside one batch window share a token)
    pub use_bud: bool,
    bud_rate: f64,
    bud_cap: f64,
    bud_floor: f64,
    bud_batch: f64,
    // latency: a fixed round trip per venue, or (`lat_heavy`) draws from an empirical quantile table through per-slot
    // uniforms the caller supplies, shifted by orders in flight and by bursts, plus gateway queueing
    lat_heavy: bool,
    scalar: [i64; 2],
    sync_scalar: i64,
    hol: i64,
    c_hedge: [i64; 2],
    t_ref: i64,
    pf_base: f64,
    pm_scale: f64,
    sync_base: f64,
    sync_jit: f64,
    q_sh: f64,
    bn_sh: f64,
    // a burst: the move signal within 3 s is at or over its threshold
    use_mv: bool,
    mv_bp: f64,
}

impl EP {
    /// All engine scalar parameter names read by `EP::from_args`.
    pub const PARAM_NAMES: &'static [&'static str] = &[
        "tick", "min_size", "max_fair_spr", "mid_lo", "lo_t", "hi_t", "use_pf", "use_pm",
        "pf_local_see", "pm_see", "pf_see", "pm_local_see", "pf_taker_hold", "pm_taker_hold",
        "pm_fee_rate", "pf_q_cut", "pm_q_cut", "pf_replace_ms", "pm_replace_ms",
        "pf_resched", "pm_resched", "pf_relay_rest", "pm_relay_rest", "pf_bound",
        "pf_cash", "pm_cash", "pf_settle_ms", "pm_settle_ms", "use_bud", "bud_rate",
        "bud_cap", "bud_floor", "bud_batch", "lat_heavy", "pf_scalar", "pm_scalar",
        "sync_scalar", "hol", "pf_c_hedge", "pm_c_hedge", "t_ref", "pf_base", "pm_scale",
        "sync_base", "sync_jit", "q_sh", "bn_sh", "use_mv", "mv_bp",
    ];

    fn from_args(a: &Args) -> Res<EP> {
        let two_f = |n: &str| Ok::<_, String>([a.f(&format!("pf_{n}"))?, a.f(&format!("pm_{n}"))?]);
        let two_i = |n: &str| Ok::<_, String>([a.i(&format!("pf_{n}"))?, a.i(&format!("pm_{n}"))?]);
        let two_on = |n: &str| Ok::<_, String>([a.on(&format!("pf_{n}"))?, a.on(&format!("pm_{n}"))?]);
        let p = EP {
            tick: a.f("tick")?,
            min_size: a.f("min_size")?,
            max_fair_spr: a.f("max_fair_spr")?,
            mid_lo: a.f("mid_lo")?,
            lo_t: a.i("lo_t")?,
            hi_t: a.i("hi_t")?,
            enabled: [a.on("use_pf")?, a.on("use_pm")?],
            see: [[a.i("pf_local_see")?, a.i("pm_see")?], [a.i("pf_see")?, a.i("pm_local_see")?]],
            taker_hold: two_i("taker_hold")?,
            pm_fee_rate: a.f("pm_fee_rate")?,
            q_cut: two_f("q_cut")?,
            replace_ms: two_i("replace_ms")?,
            resched_after_cancel: two_on("resched")?,
            relay_rest: two_on("relay_rest")?,
            pf_bound: a.on("pf_bound")?,
            cash: two_f("cash")?,
            settle_ms: two_i("settle_ms")?,
            use_bud: a.on("use_bud")?,
            bud_rate: a.f("bud_rate")?,
            bud_cap: a.f("bud_cap")?,
            bud_floor: a.f("bud_floor")?,
            bud_batch: a.f("bud_batch")?,
            lat_heavy: a.on("lat_heavy")?,
            scalar: two_i("scalar")?,
            sync_scalar: a.i("sync_scalar")?,
            hol: a.i("hol")?,
            c_hedge: two_i("c_hedge")?,
            t_ref: a.i("t_ref")?,
            pf_base: a.f("pf_base")?,
            pm_scale: a.f("pm_scale")?,
            sync_base: a.f("sync_base")?,
            sync_jit: a.f("sync_jit")?,
            q_sh: a.f("q_sh")?,
            bn_sh: a.f("bn_sh")?,
            use_mv: a.on("use_mv")?,
            mv_bp: a.f("mv_bp")?,
        };
        let lags = [p.see[0], p.see[1], p.taker_hold, p.settle_ms, [p.sync_scalar, 0]];
        if lags.iter().flatten().any(|&x| x < 0) || p.sync_base < 0.0 || p.sync_jit < 0.0 || p.pm_fee_rate < 0.0 {
            return Err("latencies, view lags, holds, fees and settlement times cannot be negative".into());
        }
        // an order answered in the millisecond it was sent could be followed by another in that millisecond, for ever
        if p.scalar.iter().any(|&x| x < 1) {
            return Err("`pf_scalar` and `pm_scalar`, the round trips, must be at least 1 ms".into());
        }
        Ok(p)
    }
}

/// What the latency model reads: uniforms per slot (venue 0, venue 1, sync), the quantile table (and optional
/// venue-1-specific quantile table e.g. AWS PrivateLink), and the burst signal.
#[derive(Clone, Copy)]
struct Wire<'a> {
    u: [&'a [f64]; 3],
    q: &'a [f64],
    ms: &'a [f64],
    pm_q: &'a [f64],
    pm_ms: &'a [f64],
    mv_t: &'a [i64],
    mv_sig: &'a [f64],
    mv_thr: &'a [f64],
}

impl<'a> Wire<'a> {
    fn from_args(a: &Args<'a>, p: &EP) -> Res<Self> {
        let w = Wire {
            u: [a.f64s("u_pf")?, a.f64s("u_pm")?, a.f64s("u_sy")?],
            q: a.f64s("lat_q")?,
            ms: a.f64s("lat_ms")?,
            pm_q: a.f64s("pm_lat_q")?,
            pm_ms: a.f64s("pm_lat_ms")?,
            mv_t: a.i64s("mv_t")?,
            mv_sig: a.f64s("mv_sig")?,
            mv_thr: a.f64s("mv_thr")?,
        };
        if w.mv_sig.len() != w.mv_t.len() || (!w.mv_thr.is_empty() && w.mv_thr.len() != w.mv_t.len()) {
            return Err("`mv_t`, `mv_sig`, `mv_thr` differ in length".into());
        }
        sorted(w.mv_t, "the burst signal")?;
        if (!w.pm_q.is_empty() || !w.pm_ms.is_empty()) && (w.pm_q.len() < 2 || w.pm_q.len() != w.pm_ms.len()) {
            return Err("`pm_lat_q` and `pm_lat_ms` must have matching length >= 2".into());
        }
        if p.lat_heavy {
            if w.u.iter().any(|u| u.len() != LAT_SLOTS) {
                return Err(format!("lat_heavy needs u_pf, u_pm, u_sy of {LAT_SLOTS} uniforms each"));
            }
            if w.q.len() < 2 || w.q.len() != w.ms.len() {
                return Err("lat_heavy needs the quantile table lat_q / lat_ms".into());
            }
        }
        Ok(w)
    }
}

/// One of our quotes as the venue has it.
#[derive(Clone, Copy, Default)]
struct Quote {
    on: bool,
    sell: bool,
    id: u32,
    px: f64,
    left: f64,
    /// shares that trade before us at our price
    ahead: f64,
    /// first book row that has not been used to cap `ahead`
    row: usize,
}

#[derive(Clone, Copy)]
enum What {
    /// a quote reaches the venue, `wire` ms after it was sent
    Place { wire: i64, px: f64, size: f64, sell: bool },
    Cancel { wire: i64 },
    /// the taker order of this side (`Core::taker`) matches
    Take { wire: i64 },
    /// the desk hears of a fill of its quote `id`
    Filled { id: u32, size: f64, usd: f64, sell: bool, how: i64 },
    /// the other site hears of a fill (signed YES shares + exact fill details + tag), of a quote coming or going
    PeerNet { k: u8, size: f64, usd: f64, sell: bool, yes: f64, how: i64 },
    PeerRest { on: bool },
    /// shares become sellable, proceeds spendable
    Settled { shares: f64, usd: f64 },
}

#[derive(Clone, Copy)]
struct Ev {
    t: i64,
    seq: u32,
    v: u8,
    k: u8,
    what: What,
}
impl PartialEq for Ev {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Ev {}
impl PartialOrd for Ev {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ev {
    fn cmp(&self, o: &Self) -> Ordering {
        (self.t, self.seq).cmp(&(o.t, o.seq))
    }
}

/// `px` is what a share cost, or brought in a sale, with taker fees.
#[derive(Clone, Copy)]
pub struct Fill {
    pub t: i64,
    pub k: usize,
    pub px: f64,
    pub size: f64,
    pub how: i64,
}

/// Engine counters; two entries are venue 0 and venue 1.
#[derive(Clone, Default)]
pub struct Stats {
    pub decisions: [i64; 2],
    pub joins: [i64; 2],
    pub moves: [i64; 2],
    /// quotes refused because they would have crossed when they arrived
    pub rejects: [i64; 2],
    /// fills while a cancel was in flight
    pub sweeps: [i64; 2],
    pub opp_dir: i64,
    pub same_dir: i64,
    pub max_abs_net: f64,
    pub end_abs_net: f64,
    pub p99_lat: [f64; 2],
    pub budget_waits: i64,
    /// a cancel with nothing resting, a place on top of a resting quote, or one under the minimum size
    pub bad_actions: i64,
    pub taker_att: [i64; 2],
    pub taker_fills: [i64; 2],
    pub taker_sh: [f64; 2],
    pub taker_fee: [f64; 2],
    pub hedge_fills: i64,
    pub arb_fills: i64,
    pub pair_fills: i64,
    pub sell_fills: [i64; 2],
    pub sell_sh: [f64; 2],
    pub mk_sell_sh: [f64; 2],
    pub tk_sell_sh: [f64; 2],
    /// orders cut, dropped or refused for lack of cash or settled shares
    pub cash_waits: [i64; 2],
    pub peak_cash: [f64; 2],
    pub turnover: [f64; 2],
    pub end_gross_sh: [f64; 2],
}

/// Name, value, and whether the value is a float.
pub type Stat = (&'static str, f64, bool);

impl Stats {
    pub fn rows(&self) -> Vec<Stat> {
        let mut out: Vec<Stat> = Vec::with_capacity(48);
        let two = |out: &mut Vec<Stat>, n: [&'static str; 2], x: [f64; 2], f: bool| {
            out.extend([(n[0], x[0], f), (n[1], x[1], f)]);
        };
        let i2 = |x: [i64; 2]| [x[0] as f64, x[1] as f64];
        two(&mut out, ["pf_decisions", "pm_decisions"], i2(self.decisions), false);
        two(&mut out, ["pf_joins", "pm_joins"], i2(self.joins), false);
        two(&mut out, ["pf_moves", "pm_moves"], i2(self.moves), false);
        two(&mut out, ["pf_rejects", "pm_rejects"], i2(self.rejects), false);
        two(&mut out, ["inflight_sweeps_pf", "inflight_sweeps_pm"], i2(self.sweeps), false);
        two(&mut out, ["pf_taker_att", "pm_taker_att"], i2(self.taker_att), false);
        two(&mut out, ["pf_taker_fills", "pm_taker_fills"], i2(self.taker_fills), false);
        two(&mut out, ["pf_taker_sh", "pm_taker_sh"], self.taker_sh, true);
        two(&mut out, ["pf_taker_fee", "pm_taker_fee"], self.taker_fee, true);
        two(&mut out, ["pf_sell_fills", "pm_sell_fills"], i2(self.sell_fills), false);
        two(&mut out, ["pf_sell_sh", "pm_sell_sh"], self.sell_sh, true);
        two(&mut out, ["pf_mk_sell_sh", "pm_mk_sell_sh"], self.mk_sell_sh, true);
        two(&mut out, ["pf_tk_sell_sh", "pm_tk_sell_sh"], self.tk_sell_sh, true);
        two(&mut out, ["pf_cash_waits", "pm_cash_waits"], i2(self.cash_waits), false);
        two(&mut out, ["pf_peak_cash", "pm_peak_cash"], self.peak_cash, true);
        two(&mut out, ["pf_turnover", "pm_turnover"], self.turnover, true);
        two(&mut out, ["pf_end_gross_sh", "pm_end_gross_sh"], self.end_gross_sh, true);
        two(&mut out, ["p99_lat_pf", "p99_lat_pm"], self.p99_lat, true);
        out.extend([
            ("opp_dir_60s_pairs", self.opp_dir as f64, false),
            ("same_dir_10s_pairs", self.same_dir as f64, false),
            ("max_abs_net", self.max_abs_net, true),
            ("end_abs_net", self.end_abs_net, true),
            ("pf_budget_waits", self.budget_waits as f64, false),
            ("bad_actions", self.bad_actions as f64, false),
            ("taker_hedge_fills", self.hedge_fills as f64, false),
            ("taker_arb_fills", self.arb_fills as f64, false),
            ("taker_pair_fills", self.pair_fills as f64, false),
        ]);
        out
    }
}

/// Engine state. A strategy reads it through the methods below, each of which answers for the deciding site only.
#[derive(Clone)]
pub struct Core<'a> {
    f: Feed<'a>,
    w: Wire<'a>,
    pub p: EP,
    now: i64,
    /// the deciding site, and how many rows of each venue's book it has: `[site][venue]`
    site: usize,
    seen: [[usize; 2]; 2],

    // what each desk knows of its own venue, `[venue][side]` unless noted
    rest: [[bool; 2]; 2],
    rest_is_sell: [[bool; 2]; 2],
    infl: [[bool; 2]; 2],
    b: [[f64; 2]; 2],
    s: [[f64; 2]; 2],
    q0: [[f64; 2]; 2],
    pos: [[f64; 2]; 2],
    cost: [[f64; 2]; 2],
    hold: [[i64; 2]; 2],
    bud_tok: f64,
    lat_ewma: [f64; 2],
    in_flight: [i64; 2],
    taker_infl: [[bool; 2]; 2],
    taker_pend_yes: [f64; 2],
    /// venue v's resting flags and signed YES net as the other site knows them, and when the last news from venue
    /// v's site gets there (plus `peer_rx_t`: strictly causal timestamp when the peer last actually received news).
    rest_seen: [[bool; 2]; 2],
    net_seen: [f64; 2],
    sync_last: [i64; 2],
    peer_rx_t: [i64; 2],

    // the desk's books
    cash: [f64; 2],
    spent_net: [f64; 2],
    settled: [[f64; 2]; 2],
    infl_usd: [[f64; 2]; 2],
    infl_sell: [[f64; 2]; 2],
    dirty: [[bool; 2]; 2],
    cinfl: [[bool; 2]; 2],
    qid: [[u32; 2]; 2],
    bud_t: i64,
    bud_last_rm: i64,
    lat_ring: [[f64; 8]; 2],
    lats: [Vec<i64>; 2],
    gw_busy: [i64; 2],
    /// how many rows of the move signal are in the past
    mv_n: usize,

    // the venues' truth
    mkt: [[Quote; 2]; 2],
    mkt_rows: [usize; 2],
    net: [f64; 2],
    /// what fills the desk has not heard of yet have cost, and the shares they sold
    unheard_usd: [f64; 2],
    unheard_sold: [[f64; 2]; 2],
    last_print: [i64; 2],
    last_fill: [Option<(i64, usize)>; 2],
    taker: [[Option<Taker>; 2]; 2],
    /// levels we took from: price in 1/10000, shares, and until when the recorded book is taken to lack them
    used: [[Vec<(i64, f64, i64)>; 2]; 2],
    next_id: u32,

    seq: u32,
    heap: BinaryHeap<Reverse<Ev>>,
    /// asked-for decision times, latest first, and venues to decide in this millisecond
    wakes: [Vec<i64>; 2],
    due: [bool; 2],

    stat: Stats,
    fills: [Vec<Fill>; 2],
    /// optional decision trace, rows of `[t, v, k, code, px, size]` (0 keep, 1 cancel, 2 re-price, 3 place, 4 sell)
    trace: Option<Vec<[f64; 6]>>,
}

impl<'a> Core<'a> {
    fn new(f: Feed<'a>, w: Wire<'a>, p: EP) -> Self {
        let lat0 = [p.scalar[0] as f64, p.scalar[1] as f64];
        let purse = |x: f64| if x > 0.0 { x } else { f64::INFINITY };
        Core {
            now: NEG,
            site: 0,
            seen: [[0; 2]; 2],
            rest: [[false; 2]; 2],
            rest_is_sell: [[false; 2]; 2],
            infl: [[false; 2]; 2],
            b: [[0.0; 2]; 2],
            s: [[0.0; 2]; 2],
            q0: [[0.0; 2]; 2],
            pos: [[0.0; 2]; 2],
            cost: [[0.0; 2]; 2],
            hold: [[NEG; 2]; 2],
            rest_seen: [[false; 2]; 2],
            net_seen: [0.0; 2],
            sync_last: [NEG; 2],
            peer_rx_t: [NEG; 2],
            bud_tok: p.bud_cap,
            lat_ewma: lat0,
            in_flight: [0, 0],
            taker_infl: [[false; 2]; 2],
            taker_pend_yes: [0.0; 2],
            cash: [purse(p.cash[0]), purse(p.cash[1])],
            spent_net: [0.0; 2],
            settled: [[0.0; 2]; 2],
            infl_usd: [[0.0; 2]; 2],
            infl_sell: [[0.0; 2]; 2],
            dirty: [[false; 2]; 2],
            cinfl: [[false; 2]; 2],
            qid: [[0; 2]; 2],
            bud_t: p.lo_t,
            bud_last_rm: NEG,
            lat_ring: [[lat0[0]; 8], [lat0[1]; 8]],
            lats: [Vec::new(), Vec::new()],
            gw_busy: [NEG, NEG],
            mv_n: 0,
            mkt: [[Quote::default(); 2]; 2],
            mkt_rows: [0, 0],
            net: [0.0; 2],
            unheard_usd: [0.0; 2],
            unheard_sold: [[0.0; 2]; 2],
            last_print: [NEG; 2],
            last_fill: [None, None],
            taker: [[None; 2]; 2],
            used: Default::default(),
            next_id: 0,
            seq: 0,
            heap: BinaryHeap::with_capacity(64),
            wakes: Default::default(),
            due: [false; 2],
            stat: Stats::default(),
            fills: Default::default(),
            trace: None,
            f,
            w,
            p,
        }
    }

    // ---- what the deciding site can see ---------------------------------------------------------------------------

    /// How late the deciding site sees venue `v`.
    #[inline]
    pub fn lag(&self, v: usize) -> i64 {
        self.p.see[self.site][v]
    }

    /// The latest row of venue `v`'s book the deciding site has.
    #[inline]
    pub fn row(&self, v: usize) -> Option<usize> {
        self.seen[self.site][v].checked_sub(1)
    }

    /// The row the deciding site had when the venue's clock stood at `t` (never later than `row`).
    pub fn row_at(&self, v: usize, t: i64) -> Option<usize> {
        self.f.t[v][..self.seen[self.site][v]].partition_point(|&x| x <= t).checked_sub(1)
    }

    #[inline]
    fn check(&self, v: usize, row: usize) {
        assert!(row < self.seen[self.site][v], "book row {row} of venue {v} has not reached site {}", self.site);
    }

    #[inline]
    pub fn row_time(&self, v: usize, row: usize) -> i64 {
        self.check(v, row);
        self.f.t[v][row]
    }

    /// Best bids `[YES, NO]`; 0 for an empty side.
    #[inline]
    pub fn tops(&self, v: usize, row: usize) -> [f64; 2] {
        self.check(v, row);
        self.f.tops(v, row).map(|x| if x > 0.0 { x } else { 0.0 })
    }

    /// Prices and sizes of side `k`'s bids, best first.
    #[inline]
    pub fn bids(&self, v: usize, k: usize, row: usize) -> (&'a [f64], &'a [f64]) {
        self.check(v, row);
        self.f.side(v, k, row)
    }

    /// YES mid of a row, when both sides are quoted.
    #[inline]
    pub fn mid(&self, v: usize, row: usize) -> Option<f64> {
        let a = self.tops(v, row);
        (a[0] > 0.0 && a[1] > 0.0).then(|| 0.5 * (a[0] + (1.0 - a[1])))
    }

    /// The fair value (venue 1's YES mid) of a row, usable or not.
    #[inline]
    pub fn fair_raw(&self, row: usize) -> f64 {
        self.check(1, row);
        self.f.fyes[row]
    }

    /// The fair value the deciding site has now, if usable, and its row.
    #[inline]
    pub fn fair(&self) -> Option<(f64, usize)> {
        self.usable(self.row(1)?, self.now - self.lag(1))
    }

    /// Physical liveness of venue `v`'s book feed at the deciding site (distinct from `fair()`'s
    /// quoting bounds `[mid_lo, 1 - mid_lo]` and spread cap).
    ///
    /// Returns `(feed_alive, mark_mid)`: true whenever the latest observed row is within `FAIR_MAX_AGE_MS`
    /// and carries at least one valid side (two-sided finite mid, or exact mirror-symmetric one-sided extreme mark).
    #[inline]
    pub fn book_feed_status(&self, v: usize) -> (bool, Option<f64>) {
        let Some(row) = self.row(v) else {
            return (false, None);
        };
        let t = self.now - self.lag(v);
        if t - self.f.t[v][row] > FAIR_MAX_AGE_MS {
            return (false, None);
        }
        if v == 1 {
            let x = self.f.fyes[row];
            if x.is_finite() {
                return (true, Some(x));
            }
        }
        let tp = self.f.tops(v, row);
        match (tp[0] > 0.0, tp[1] > 0.0) {
            (true, true) => (true, Some(0.5 * (tp[0] + (1.0 - tp[1])))),
            (true, false) => (true, Some(0.5 * (tp[0] + 1.0))),
            (false, true) => (true, Some(0.5 * (1.0 - tp[1]))),
            (false, false) => (false, None),
        }
    }

    /// Physical liveness of venue 1's fair-value book feed at the deciding site.
    #[inline]
    pub fn fair_feed_status(&self) -> (bool, Option<f64>) {
        self.book_feed_status(1)
    }

    /// The fair value the deciding site had when venue 1's clock stood at `t`, if it was usable then.
    pub fn fair_at(&self, t: i64) -> Option<f64> {
        Some(self.usable(self.row_at(1, t)?, t)?.0)
    }

    #[inline]
    fn usable(&self, row: usize, t: i64) -> Option<(f64, usize)> {
        let x = self.f.fyes[row];
        let ok = t - self.f.t[1][row] <= FAIR_MAX_AGE_MS
            && !(self.f.fspr[row] > self.p.max_fair_spr + EPS)
            && x >= self.p.mid_lo - EPS
            && x <= 1.0 - self.p.mid_lo + EPS;
        ok.then_some((x, row))
    }

    // ---- what the desk knows of its own business -------------------------------------------------------------------
    //
    // A desk has its own venue's state and what the other site told it, nothing else. Asking for more is a mistake in
    // the strategy and stops the replay.

    #[inline]
    fn own(&self, v: usize) -> usize {
        assert!(v == self.site, "the desk of venue {} asked for venue {v}'s own state", self.site);
        v
    }

    #[inline]
    fn peer(&self, from: usize) -> usize {
        assert!(from != self.site, "the desk of venue {from} asked what the other site has heard of its venue");
        from
    }

    /// The other venue's resting flags, as far as its site has told this one.
    #[inline]
    pub fn rest_seen(&self, from: usize) -> [bool; 2] {
        self.rest_seen[self.peer(from)]
    }

    /// The other venue's signed YES net, as far as its site has told this one.
    #[inline]
    pub fn net_seen(&self, from: usize) -> f64 {
        self.net_seen[self.peer(from)]
    }

    /// Strictly causal timestamp when this site last received a fill/rest sync message from `from` (`NEG` if none).
    #[inline]
    pub fn peer_rx_time(&self, from: usize) -> i64 {
        self.peer_rx_t[self.peer(from)]
    }

    /// Venue 0's configured order-budget cap.
    #[inline]
    pub fn bud_cap(&self) -> f64 {
        self.own(0);
        self.p.bud_cap
    }

    /// Net cash currently spent (buys minus settled sale proceeds) on venue `v`.
    #[inline]
    pub fn spent_net(&self, v: usize) -> f64 {
        self.spent_net[self.own(v)]
    }

    /// Configured cash cap on venue `v` (`0.0` means unlimited).
    #[inline]
    pub fn cash_cap(&self, v: usize) -> f64 {
        self.p.cash[self.own(v)]
    }

    /// No quoting on side `k` before `t`. An order that lands inside the hold wakes the venue.
    #[inline]
    pub fn set_hold(&mut self, v: usize, k: usize, t: i64) {
        self.hold[self.own(v)][k] = t;
    }

    /// Venue 0's order budget, in orders.
    #[inline]
    pub fn bud_tok(&self) -> f64 {
        self.own(0);
        self.bud_tok
    }

    /// Cost of the shares held on venue `v`.
    #[inline]
    pub fn spent(&self, v: usize) -> f64 {
        self.cost[self.own(v)][0] + self.cost[v][1]
    }

    /// Taker fee per share using the engine's configured venue-1 fee rate (`pm_fee_rate`).
    #[inline(always)]
    pub fn taker_fee(&self, v: usize, px: f64, mult: f64) -> f64 {
        taker_fee_with(v, px, mult, self.p.pm_fee_rate)
    }

    /// Cash bound by quotes and orders that could still buy.
    fn reserved(&self, v: usize) -> f64 {
        let mut usd = 0.0;
        for k in 0..2 {
            if self.rest[v][k] && !self.rest_is_sell[v][k] {
                usd += self.b[v][k] * self.s[v][k];
            }
            usd += self.infl_usd[v][k];
            if let Some(o) = self.taker[v][k].filter(|o| !o.sell) {
                usd += o.size * (o.limit + self.taker_fee(v, o.limit, o.fee_mult));
            }
        }
        usd
    }

    /// Cash free for a new order; infinite without a cash limit.
    pub fn free_cash(&self, v: usize) -> f64 {
        mx(0.0, self.cash[self.own(v)] - self.reserved(v))
    }

    /// Settled shares of `tok` that no order of ours is selling.
    pub fn free_shares(&self, v: usize, tok: usize) -> f64 {
        let k = 1 - tok;
        let resting = if self.rest[self.own(v)][k] && self.rest_is_sell[v][k] { self.s[v][k] } else { 0.0 };
        let taking = self.taker[v][k].filter(|o| o.sell).map_or(0.0, |o| o.size);
        mx(0.0, self.settled[v][tok] - resting - self.infl_sell[v][k] - taking)
    }

    /// Size of the in-flight taker order on `(v, k)` after `afford` capping (`0.0` if none in flight).
    #[inline]
    pub fn taker_size(&self, v: usize, k: usize) -> f64 {
        self.taker[self.own(v)][k].map_or(0.0, |o| o.size)
    }

    /// The slowest of venue `v`'s last 8 round trips.
    pub fn ring_max(&self, v: usize) -> f64 {
        self.lat_ring[self.own(v)].iter().fold(f64::MIN, |m, &x| mx(m, x))
    }

    /// Asks for another decision of the desk's venue at `t` (ignored outside the quoting window).
    pub fn sched(&mut self, v: usize, t: i64) {
        self.wake(self.own(v), t);
    }

    fn wake(&mut self, v: usize, t: i64) {
        let t = t.max(self.now + 1);
        if t < self.p.hi_t {
            let w = &mut self.wakes[v];
            let i = w.partition_point(|&x| x > t);
            if w.get(i) != Some(&t) {
                w.insert(i, t);
            }
        }
    }

    // ---- latency --------------------------------------------------------------------------------------------------

    fn push(&mut self, t: i64, v: usize, k: usize, what: What) {
        self.seq += 1;
        self.heap.push(Reverse(Ev { t, seq: self.seq, v: v as u8, k: k as u8, what }));
    }

    fn is_burst(&mut self) -> bool {
        if !self.p.use_mv {
            return false;
        }
        self.mv_n = advance(self.w.mv_t, self.mv_n, self.now);
        let Some(i) = self.mv_n.checked_sub(1) else { return false };
        let thr = if self.w.mv_thr.is_empty() { self.p.mv_bp } else { self.w.mv_thr[i] };
        self.now - self.w.mv_t[i] <= 3000 && self.w.mv_sig[i].abs() >= thr
    }

    #[inline]
    fn slot_u(&self, which: usize, slots_on: i64) -> f64 {
        let slot = (self.now - self.p.t_ref).div_euclid(SLOT_MS) + slots_on;
        self.w.u[which][(slot & (LAT_SLOTS as i64 - 1)) as usize]
    }

    /// Round trip of an order or a cancel sent now to venue `v`.
    fn order_lat(&mut self, v: usize, is_cancel: bool) -> i64 {
        if !self.p.lat_heavy {
            return self.p.scalar[v];
        }
        let burst = if self.is_burst() { self.p.bn_sh } else { 0.0 };
        let draw = |c: &Self, u: f64| {
            if v == 0 {
                c.p.pf_base + interp(mn(0.998, u), c.w.q, c.w.ms)
            } else {
                let (q, ms) = if c.w.pm_q.is_empty() { (c.w.q, c.w.ms) } else { (c.w.pm_q, c.w.pm_ms) };
                c.p.pm_scale * interp(mn(0.998, u), q, ms)
            }
        };
        let u = self.slot_u(v, 0);
        let ms = if is_cancel && self.p.c_hedge[v] > 0 {
            // a second copy over its own connection goes out `c_hedge` later; the faster one counts
            let first = draw(self, u + 0.5 * burst);
            let second = draw(self, self.slot_u(v, HEDGE_SLOTS) + 0.5 * burst);
            mn(first, self.p.c_hedge[v] as f64 + second).round_ties_even() as i64
        } else {
            let first = draw(self, u + self.p.q_sh * self.in_flight[v].min(4) as f64 + burst);
            let wait = (self.gw_busy[v] - self.now).max(0);
            self.gw_busy[v] = self.gw_busy[v].max(self.now) + self.p.hol;
            first.round_ties_even() as i64 + wait
        };
        ms.clamp(10, 6500)
    }

    /// When news sent now from venue `v`'s site reaches the other one. It travels on one connection, so nothing
    /// overtakes what was sent before it.
    fn sync_at(&mut self, v: usize) -> i64 {
        let lag = if self.p.lat_heavy {
            let u = mx(1e-6, 1.0 - self.slot_u(2, 0));
            let jit = -self.p.sync_jit * u.ln() * if self.is_burst() { 1.35 } else { 1.0 };
            mn(self.p.sync_base + jit, 1200.0).round_ties_even() as i64
        } else {
            self.p.sync_scalar
        };
        self.sync_last[v] = self.sync_last[v].max(self.now + lag);
        self.sync_last[v]
    }

    /// The answer to an order is back after `wire` ms.
    fn answered(&mut self, v: usize, wire: i64) {
        let x = wire as f64;
        self.in_flight[v] -= 1;
        self.lat_ewma[v] = 0.75 * self.lat_ewma[v] + 0.25 * x;
        self.lat_ring[v][self.lats[v].len() & 7] = x;
        self.lats[v].push(wire);
    }

    // ---- orders ---------------------------------------------------------------------------------------------------

    fn bud_refill(&mut self) {
        let dt = self.now - self.bud_t;
        if dt > 0 {
            self.bud_tok = mn(self.p.bud_cap, self.bud_tok + dt as f64 * self.p.bud_rate);
            self.bud_t = self.now;
        }
    }

    fn bud_wait(&mut self, v: usize) {
        self.stat.budget_waits += 1;
        self.wake(v, self.now + (((1.0 - self.bud_tok) / self.p.bud_rate).ceil() as i64).max(1));
    }

    /// Cuts `size` to what cash or settled shares allow; 0 when that is under the minimum.
    fn afford(&mut self, v: usize, k: usize, size: f64, usd_per_share: f64, sell: bool) -> f64 {
        let room = if sell {
            floor_shares(self.free_shares(v, 1 - k))
        } else if self.cash[v].is_finite() {
            floor_shares(self.free_cash(v) / usd_per_share)
        } else {
            return size;
        };
        if room >= size - EPS {
            return size;
        }
        self.stat.cash_waits[v] += 1;
        if room >= self.p.min_size - EPS { room } else { 0.0 }
    }

    fn note_peak_cash(&mut self, v: usize) {
        self.stat.peak_cash[v] = mx(self.stat.peak_cash[v], self.spent_net[v] + self.reserved(v));
    }

    /// Sends a taker order on `(v, k)`. False when one is under way, the budget is empty or it cannot be paid.
    pub fn take(&mut self, v: usize, k: usize, mut o: Taker) -> bool {
        if self.taker_infl[self.own(v)][k] || (v == 0 && self.p.use_bud && self.bud_tok < 1.0) {
            return false;
        }
        let fee = self.taker_fee(v, o.limit, o.fee_mult);
        o.size = self.afford(v, k, o.size, o.limit + fee, o.sell);
        if o.size < self.p.min_size - EPS {
            return false;
        }
        if v == 0 && self.p.use_bud {
            self.bud_tok -= 1.0;
        }
        let wire = self.order_lat(v, false);
        self.taker[v][k] = Some(o);
        self.taker_infl[v][k] = true;
        self.taker_pend_yes[v] += if k == 0 { o.size } else { -o.size };
        self.in_flight[v] += 1;
        self.stat.taker_att[v] += 1;
        self.note_peak_cash(v);
        self.push(self.now + wire + self.p.taker_hold[v], v, k, What::Take { wire });
        true
    }

    fn cancel(&mut self, v: usize, k: usize, must_go: bool) {
        if !self.rest[v][k] {
            self.stat.bad_actions += 1;
            return;
        }
        if v == 0 && self.p.use_bud {
            if !must_go && self.bud_tok < 1.0 {
                self.bud_wait(v);
                return;
            }
            if must_go || (self.now - self.bud_last_rm) as f64 >= self.p.bud_batch {
                self.bud_last_rm = self.now;
                self.bud_tok = mx(self.p.bud_floor, self.bud_tok - 1.0);
            }
        }
        let wire = self.order_lat(v, true);
        self.infl[v][k] = true;
        self.cinfl[v][k] = true;
        self.in_flight[v] += 1;
        self.push(self.now + wire, v, k, What::Cancel { wire });
    }

    fn place(&mut self, v: usize, k: usize, px: f64, size: f64, sell: bool) {
        if self.rest[v][k] || size < self.p.min_size - EPS || !(self.p.tick - EPS..=1.0 - self.p.tick + EPS).contains(&px) {
            self.stat.bad_actions += 1;
            return;
        }
        if v == 0 && self.p.use_bud && self.bud_tok < 1.0 {
            self.bud_wait(v);
            return;
        }
        let size = self.afford(v, k, size, px, sell);
        if size <= 0.0 {
            return;
        }
        if v == 0 && self.p.use_bud {
            self.bud_tok -= 1.0;
        }
        let wire = self.order_lat(v, false);
        self.infl[v][k] = true;
        if sell {
            self.infl_sell[v][k] = size;
        } else {
            self.infl_usd[v][k] = px * size;
        }
        self.in_flight[v] += 1;
        self.note_peak_cash(v);
        self.push(self.now + wire, v, k, What::Place { wire, px, size, sell });
    }

    /// The last book row of venue `v` at or before now, as the venue has it.
    fn mkt_row(&mut self, v: usize) -> Option<usize> {
        self.mkt_rows[v] = advance(self.f.t[v], self.mkt_rows[v], self.now);
        self.mkt_rows[v].checked_sub(1)
    }

    /// Whether an order that has just reached the venue is paid for. The desk may have counted on cash or shares that a
    /// fill it has not heard of yet took.
    fn covered(&mut self, v: usize, k: usize, size: f64, usd_per_share: f64, sell: bool) -> bool {
        let bound = |k: usize| Some(self.mkt[v][k]).filter(|q| q.on && q.sell == sell);
        let ok = if sell {
            self.settled[v][1 - k] - self.unheard_sold[v][k] - bound(k).map_or(0.0, |q| q.left) >= size - EPS
        } else {
            let quotes: f64 = (0..2).filter_map(bound).map(|q| q.px * q.left).sum();
            self.cash[v] - self.unheard_usd[v] - quotes >= size * usd_per_share - EPS
        };
        self.stat.cash_waits[v] += !ok as i64;
        ok
    }

    fn placed(&mut self, v: usize, k: usize, px: f64, size: f64, sell: bool) {
        self.infl_usd[v][k] = 0.0;
        self.infl_sell[v][k] = 0.0;
        if !self.covered(v, k, size, px, sell) {
            self.due[v] = true;
            return;
        }
        let row = self.mkt_row(v);
        let opp = row.map_or(0.0, |r| self.f.tops(v, r)[1 - k]);
        if opp > 0.0 && px >= rnd(1.0 - opp, 1e4) - EPS {
            self.stat.rejects[v] += 1;
            self.due[v] = true;
            return;
        }
        let ahead = row.map_or(0.0, |r| {
            let (p, s) = self.f.side(v, k, r);
            level_size(p, s, px)
        });
        self.next_id += 1;
        self.mkt[v][k] = Quote { on: true, sell, id: self.next_id, px, left: size, ahead, row: row.map_or(0, |r| r + 1) };
        self.qid[v][k] = self.next_id;
        self.rest[v][k] = true;
        self.rest_is_sell[v][k] = sell;
        self.b[v][k] = px;
        self.s[v][k] = size;
        self.q0[v][k] = size;
        self.stat.joins[v] += 1;
    }

    // ---- fills ----------------------------------------------------------------------------------------------------

    /// Shares that left the queue without a print: a shown size at our price below the assumed queue caps it.
    fn cap_queue(&mut self, k: usize) {
        let (ts, from, to) = (self.f.t[0], self.last_print[k] + PRINT_TOL_MS, self.now - PRINT_TOL_MS);
        let mut q = self.mkt[0][k];
        q.row = advance(ts, q.row, from);
        while q.row < ts.len() && ts[q.row] < to {
            let (p, s) = self.f.side(0, k, q.row);
            q.ahead = mn(q.ahead, level_size(p, s, q.px));
            q.row += 1;
        }
        self.mkt[0][k] = q;
    }

    /// Print `i` of venue `v` against our quote on the side it hit.
    fn print(&mut self, v: usize, i: usize) {
        let (k, x, size) = (self.f.pr_k[v][i] as usize, self.f.pr_px[v][i], self.f.pr_q[v][i]);
        if self.mkt[v][k].on {
            if v == 0 && self.p.pf_bound {
                self.cap_queue(k);
            }
            let q = &mut self.mkt[v][k];
            let (f, how) = if x < q.px - EPS {
                q.ahead = 0.0;
                (mn(q.left, size), HOW_THROUGH)
            } else if x <= q.px + EPS {
                let over = size - q.ahead;
                q.ahead = mx(0.0, -over);
                (if over > EPS { mn(q.left, over) * self.p.q_cut[v] } else { 0.0 }, HOW_QUEUE)
            } else {
                (0.0, HOW_QUEUE)
            };
            if f > EPS {
                q.left -= f;
                q.on = q.left > EPS;
                let Quote { id, px, sell, .. } = *q;
                self.stat.sweeps[v] += self.cinfl[v][k] as i64;
                self.fills[v].push(Fill { t: self.now, k, px, size: f, how });
                self.traded(v, k, f);
                let usd = f * if sell { 1.0 - px } else { px };
                if sell {
                    self.unheard_sold[v][k] += f;
                } else {
                    self.unheard_usd[v] += usd;
                }
                self.push(self.now + self.p.see[v][v], v, k, What::Filled { id, size: f, usd, sell, how });
            }
        }
        if v == 0 {
            self.last_print[k] = self.now;
        }
    }

    /// Our true exposure after a fill, and how fills of the two venues follow each other.
    fn traded(&mut self, v: usize, k: usize, f: f64) {
        self.net[v] += if k == 0 { f } else { -f };
        self.stat.max_abs_net = mx(self.stat.max_abs_net, (self.net[0] + self.net[1]).abs());
        if let Some((t, side)) = self.last_fill[1 - v] {
            if side == k && self.now - t <= 10_000 {
                self.stat.same_dir += 1;
            } else if side != k && self.now - t <= 60_000 {
                self.stat.opp_dir += 1;
            }
        }
        self.last_fill[v] = Some((self.now, k));
    }

    /// The desk books a fill it has just heard of and tells the other site. `usd`: paid, or received in a sale.
    fn book<S: Strategy>(&mut self, s: &mut S, v: usize, k: usize, f: f64, usd: f64, sell: bool, how: i64) {
        let (mut shares, mut cash) = (0.0, 0.0);
        if sell {
            let tok = 1 - k;
            let avg = if self.pos[v][tok] > EPS { self.cost[v][tok] / self.pos[v][tok] } else { 0.0 };
            self.cost[v][tok] = mx(0.0, self.cost[v][tok] - avg * f);
            self.pos[v][tok] = mx(0.0, self.pos[v][tok] - f);
            self.settled[v][tok] = mx(0.0, self.settled[v][tok] - f);
            self.stat.sell_fills[v] += 1;
            self.stat.sell_sh[v] += f;
            if how == HOW_THROUGH || how == HOW_QUEUE {
                self.stat.mk_sell_sh[v] += f;
            } else {
                self.stat.tk_sell_sh[v] += f;
            }
            cash = usd;
        } else {
            self.pos[v][k] += f;
            self.cost[v][k] += usd;
            self.cash[v] -= usd;
            self.spent_net[v] += usd;
            shares = f;
        }
        self.stat.turnover[v] += usd;
        if self.p.settle_ms[v] > 0 {
            self.push(self.now + self.p.settle_ms[v], v, k, What::Settled { shares, usd: cash });
        } else {
            self.settle(v, k, shares, cash);
        }
        s.on_fill_at(self.now, v, k, f, usd, sell, how);
        self.due[v] = true;
        let t = self.sync_at(v);
        self.push(t, v, k, What::PeerNet { k: k as u8, size: f, usd, sell, yes: if k == 0 { f } else { -f }, how });
    }

    fn settle(&mut self, v: usize, k: usize, shares: f64, usd: f64) {
        self.settled[v][k] += shares;
        self.cash[v] += usd;
        self.spent_net[v] -= usd;
    }

    /// Shares we recently took at price `key` of side `k`'s ask; the recorded book does not know they are gone.
    fn used_at(&self, v: usize, k: usize, key: i64) -> f64 {
        self.used[v][k].iter().find(|x| x.0 == key && self.now < x.2).map_or(0.0, |x| x.1)
    }

    /// Whether the best ask a strategy sees at `row` has too little left after our own recent takes.
    pub fn ask_used_up(&self, v: usize, k: usize, row: usize, ask: f64, depth_frac: f64) -> bool {
        let used = self.used_at(self.own(v), k, price_key(ask));
        used > 0.0 && self.bids(v, 1 - k, row).1[0] * depth_frac - used < self.p.min_size - EPS
    }

    /// Our taker order meets the book as it is after the venue's hold.
    fn matched<S: Strategy>(&mut self, s: &mut S, v: usize, k: usize) {
        self.taker_infl[v][k] = false;
        let Some(o) = self.taker[v][k].take() else { return };
        self.taker_pend_yes[v] -= if k == 0 { o.size } else { -o.size };
        let Some(row) = self.mkt_row(v) else {
            s.on_taker_done(v, k, o.size, 0.0, o.tag);
            return;
        };
        let lim_fee = self.taker_fee(v, o.limit, o.fee_mult);
        if !self.covered(v, k, o.size, o.limit + lim_fee, o.sell) {
            s.on_taker_done(v, k, o.size, 0.0, o.tag);
            return;
        }
        let (now, until) = (self.now, self.now + o.deplete_ms);
        self.used[v][k].retain(|x| now < x.2);
        let (px, sz) = self.f.side(v, 1 - k, row);
        let (mut left, mut cost, mut fees) = (o.size, 0.0, 0.0);
        for (&bid, &shown) in px.iter().zip(sz) {
            if left <= EPS {
                break;
            }
            if !(bid > 0.0 && shown > 0.0 && bid.is_finite() && shown.is_finite()) {
                continue;
            }
            let ask = rnd(1.0 - bid, 1e4);
            if ask > o.limit + EPS {
                break;
            }
            let key = price_key(ask);
            let f = mn(left, shown * o.depth_frac - self.used_at(v, k, key));
            if f <= EPS {
                continue;
            }
            cost += f * ask;
            fees += f * self.taker_fee(v, ask, o.fee_mult);
            left -= f;
            match self.used[v][k].iter_mut().find(|x| x.0 == key) {
                Some(x) => (x.1, x.2) = (x.1 + f, until),
                None => self.used[v][k].push((key, f, until)),
            }
        }
        let f = o.size - left;
        s.on_taker_done(v, k, o.size, f, o.tag);
        if f <= EPS {
            return;
        }
        // buying token k at `ask` and selling token 1 - k at `1 - ask` are the same trade
        let usd = if o.sell { f - cost - fees } else { cost + fees };
        self.fills[v].push(Fill { t: now, k, px: (cost + fees) / f, size: f, how: o.tag });
        self.stat.taker_fills[v] += 1;
        self.stat.taker_sh[v] += f;
        self.stat.taker_fee[v] += fees;
        match o.tag {
            HOW_TAKER_HEDGE | HOW_TAKER_SELL_TP => self.stat.hedge_fills += 1,
            HOW_TAKER_PAIR => self.stat.pair_fills += 1,
            _ => self.stat.arb_fills += 1,
        }
        self.traded(v, k, f);
        self.book(s, v, k, f, usd, o.sell, o.tag);
    }

    // ---- the clock ------------------------------------------------------------------------------------------------

    fn arrive<S: Strategy>(&mut self, s: &mut S, e: Ev) {
        let (v, k) = (e.v as usize, e.k as usize);
        let rested = self.rest[v][k];
        match e.what {
            What::Place { wire, px, size, sell } => {
                self.answered(v, wire);
                self.infl[v][k] = false;
                self.placed(v, k, px, size, sell);
                self.due[v] |= self.dirty[v][k] || self.now < self.hold[v][k];
            }
            What::Cancel { wire } => {
                self.answered(v, wire);
                self.infl[v][k] = false;
                self.cinfl[v][k] = false;
                self.stat.moves[v] += self.mkt[v][k].on as i64;
                self.mkt[v][k].on = false;
                self.rest[v][k] = false;
                if self.p.resched_after_cancel[v] {
                    self.due[v] |= self.p.replace_ms[v] == 0;
                    self.wake(v, self.now + self.p.replace_ms[v]);
                }
            }
            What::Take { wire } => {
                self.answered(v, wire);
                self.matched(s, v, k);
            }
            What::Filled { id, size, usd, sell, how } => {
                if sell {
                    self.unheard_sold[v][k] -= size;
                } else {
                    self.unheard_usd[v] -= usd;
                }
                if self.rest[v][k] && self.qid[v][k] == id {
                    self.s[v][k] -= size;
                    self.rest[v][k] = self.s[v][k] > EPS;
                }
                self.book(s, v, k, size, usd, sell, how);
            }
            What::PeerNet { k: pk, size, usd, sell, yes, how } => {
                self.net_seen[v] += yes;
                self.peer_rx_t[v] = self.now;
                s.on_net(v, yes);
                s.on_peer_fill_at(self.now, v, pk as usize, size, usd, sell, how);
                self.due[1 - v] = true;
            }
            What::PeerRest { on } => {
                self.rest_seen[v][k] = on;
                self.peer_rx_t[v] = self.now;
            }
            What::Settled { shares, usd } => {
                self.settle(v, k, shares, usd);
                self.due[v] = true;
            }
        }
        let rests = self.rest[v][k];
        if self.p.relay_rest[v] && rests != rested {
            let t = self.sync_at(v);
            self.push(t, v, k, What::PeerRest { on: rests });
        }
    }

    /// One decision of venue `v`: venue 0 needs both books, venue 1 its own.
    fn decide<S: Strategy>(&mut self, s: &mut S, v: usize) {
        let t = self.now;
        self.site = v;
        for u in 0..2 {
            self.seen[v][u] = advance(self.f.t[u], self.seen[v][u], t - self.p.see[v][u]);
        }
        if self.seen[v][v] == 0 || self.seen[v][1] == 0 {
            return;
        }
        self.stat.decisions[v] += 1;
        if v == 0 && self.p.use_bud {
            self.bud_refill();
        }
        s.begin(self, v, t);
        for k in 0..2 {
            self.dirty[v][k] = self.infl[v][k];
            if self.infl[v][k] {
                continue;
            }
            let act = s.side(self, v, k, t);
            if let Some(tr) = &mut self.trace {
                let (code, px, size) = match act {
                    Action::Keep => (0.0, 0.0, 0.0),
                    Action::Cancel { must_go } => (if must_go { 1.0 } else { 2.0 }, 0.0, 0.0),
                    Action::Place { px, size } => (3.0, px, size),
                    Action::PlaceSell { px, size } => (4.0, px, size),
                };
                tr.push([t as f64, v as f64, k as f64, code, px, size]);
            }
            match act {
                Action::Keep => {}
                Action::Cancel { must_go } => self.cancel(v, k, must_go),
                Action::Place { px, size } => self.place(v, k, px, size, false),
                Action::PlaceSell { px, size } => self.place(v, k, px, size, true),
            }
        }
    }

    /// Decision times of venue `v` known beforehand: its touch moves, venue 0's fair value moves by half a tick, the
    /// caller's and the strategy's own triggers, both ends of the window.
    fn plan<S: Strategy>(&self, s: &S, v: usize, asked: &[i64]) -> Vec<i64> {
        let (lo, hi) = (self.p.lo_t, self.p.hi_t);
        if !self.p.enabled[v] {
            return Vec::new();
        }
        let mut out = vec![lo, hi];
        out.extend_from_slice(asked);
        let mut last = [f64::NAN; 2];
        for (i, &t) in self.f.t[v].iter().enumerate() {
            let tops = self.f.tops(v, i);
            if tops != last {
                out.push(t + self.p.see[v][v]);
                last = tops;
            }
        }
        if v == 0 {
            let mut last = f64::NAN;
            for (&t, &x) in self.f.t[1].iter().zip(self.f.fyes) {
                let step = (x / (self.p.tick * 0.5)).round_ties_even();
                if step != last {
                    out.push(t + self.p.see[0][1]);
                    last = step;
                }
            }
        }
        s.wakes(v, &mut out);
        out.retain(|t| (lo..=hi).contains(t));
        out.sort(); // stable sort: the parts are sorted runs, which it merges
        out.dedup();
        out
    }

    fn busy(&self) -> bool {
        !self.heap.is_empty() || (0..2).any(|v| self.mkt[v].iter().any(|q| q.on))
    }

    /// Replays the round. At `hi_t` every quote is cancelled; prints still hit it until the cancel lands.
    fn run<S: Strategy>(&mut self, s: &mut S, asked: [&[i64]; 2]) {
        let plan = [self.plan(s, 0, asked[0]), self.plan(s, 1, asked[1])];
        let prints = self.f.pr_t;
        let (mut next_plan, mut next_print) = ([0usize; 2], [0usize; 2]);
        loop {
            let mut t = self.heap.peek().map_or(i64::MAX, |e| e.0.t);
            for v in 0..2 {
                let firsts = [prints[v].get(next_print[v]), plan[v].get(next_plan[v]), self.wakes[v].last()];
                t = firsts.into_iter().flatten().fold(t, |m, &x| m.min(x));
            }
            if t == i64::MAX || (t > self.p.hi_t && !self.busy()) {
                break;
            }
            self.now = t;
            for v in 0..2 {
                while prints[v].get(next_print[v]) == Some(&t) {
                    self.print(v, next_print[v]);
                    next_print[v] += 1;
                }
            }
            while self.heap.peek().is_some_and(|e| e.0.t <= t) {
                let e = self.heap.pop().unwrap().0;
                self.arrive(s, e);
            }
            for v in 0..2 {
                if plan[v].get(next_plan[v]) == Some(&t) {
                    next_plan[v] += 1;
                    self.due[v] = true;
                }
                if self.wakes[v].last() == Some(&t) {
                    self.wakes[v].pop();
                    self.due[v] = true;
                }
                if std::mem::take(&mut self.due[v]) && self.p.enabled[v] && t < self.p.hi_t {
                    self.decide(s, v);
                }
            }
            if t >= self.p.hi_t {
                for (v, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    if self.rest[v][k] && !self.infl[v][k] {
                        self.cancel(v, k, true);
                    }
                }
            }
        }
        self.stat.end_abs_net = (self.net[0] + self.net[1]).abs();
        for v in 0..2 {
            self.stat.end_gross_sh[v] = self.pos[v][0] + self.pos[v][1];
            if !self.lats[v].is_empty() {
                self.stat.p99_lat[v] = p99(&mut self.lats[v]);
            }
        }
    }

    /// Lightweight clone for a CRN counterfactual branch: drops historical fills, latencies and trace so all
    /// accumulated fills and peak cash in the clone reflect strictly `[t0, t_end]`.
    fn clone_for_branch(&self) -> Self {
        let mut c = self.clone();
        c.fills = Default::default();
        c.lats = [Vec::new(), Vec::new()];
        c.trace = None;
        for v in 0..2 {
            c.stat.peak_cash[v] = c.spent_net[v] + c.reserved(v);
            c.stat.taker_fee[v] = 0.0;
            c.stat.mk_sell_sh[v] = 0.0;
        }
        c
    }

    /// Exchange-truth YES mid on venue `v` at `self.now` (strictly `<= self.now`, never looks into the future).
    fn mkt_mid_now(&mut self, v: usize) -> (f64, bool) {
        if let Some(row) = self.mkt_row(v) {
            let a = self.f.tops(v, row);
            if a[0] > 0.0 && a[1] > 0.0 {
                return (0.5 * (a[0] + (1.0 - a[1])), true);
            }
        }
        if let Some(row1) = self.mkt_row(1) {
            let fy = self.f.fyes[row1];
            if fy.is_finite() && (0.0..=1.0).contains(&fy) {
                return (fy, true);
            }
        }
        (0.5, false)
    }

    /// Execute a single forced side action on `(v, k)` inside a CRN branch, obeying all engine physical constraints.
    fn apply_branch_act(&mut self, v: usize, k: usize, act: BranchAct) {
        self.site = v;
        self.dirty[v][k] = self.infl[v][k];
        match act {
            BranchAct::Order(ord) => {
                if self.infl[v][k] {
                    return;
                }
                match ord {
                    Action::Keep => {}
                    Action::Cancel { must_go } => self.cancel(v, k, must_go),
                    Action::Place { px, size } => self.place(v, k, px, size, false),
                    Action::PlaceSell { px, size } => self.place(v, k, px, size, true),
                }
            }
            BranchAct::Take(tk) => {
                let _ = self.take(v, k, tk);
            }
            BranchAct::CancelAndTake(tk) => {
                if self.rest[v][k] && !self.infl[v][k] {
                    self.cancel(v, k, true);
                }
                let _ = self.take(v, k, tk);
            }
        }
    }

    /// Run a CRN branch from `(t0, v0)` up to `stop_t` (draining past `hi_t` identically to `Core::run` when
    /// `stop_t >= self.p.hi_t`).
    fn run_branch<S: Strategy>(
        &mut self,
        s: &mut S,
        plan: &[Vec<i64>; 2],
        mut next_plan: [usize; 2],
        mut next_print: [usize; 2],
        v0: usize,
        forced: [BranchAct; 2],
        pending_v1: bool,
        stop_t: i64,
    ) -> BranchOutcome {
        let t0 = self.now;
        self.site = v0;
        self.stat.decisions[v0] += 1;
        for k in 0..2 {
            self.apply_branch_act(v0, k, forced[k]);
        }
        if pending_v1 {
            if plan[1].get(next_plan[1]) == Some(&t0) {
                next_plan[1] += 1;
                self.due[1] = true;
            }
            if self.wakes[1].last() == Some(&t0) {
                self.wakes[1].pop();
                self.due[1] = true;
            }
            if std::mem::take(&mut self.due[1]) && self.p.enabled[1] && t0 < self.p.hi_t {
                self.decide(s, 1);
            }
        }
        if t0 >= self.p.hi_t {
            for (v, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                if self.rest[v][k] && !self.infl[v][k] {
                    self.cancel(v, k, true);
                }
            }
        }

        let stop_at_end = stop_t >= self.p.hi_t;
        let prints = self.f.pr_t;
        loop {
            let mut t = self.heap.peek().map_or(i64::MAX, |e| e.0.t);
            for v in 0..2 {
                let firsts = [prints[v].get(next_print[v]), plan[v].get(next_plan[v]), self.wakes[v].last()];
                t = firsts.into_iter().flatten().fold(t, |m, &x| m.min(x));
            }
            if t == i64::MAX {
                break;
            }
            if !stop_at_end && t > stop_t {
                self.now = stop_t;
                break;
            }
            if stop_at_end && t > self.p.hi_t && !self.busy() {
                break;
            }
            self.now = t;
            for v in 0..2 {
                while prints[v].get(next_print[v]) == Some(&t) {
                    self.print(v, next_print[v]);
                    next_print[v] += 1;
                }
            }
            while self.heap.peek().is_some_and(|e| e.0.t <= t) {
                let e = self.heap.pop().unwrap().0;
                self.arrive(s, e);
            }
            for v in 0..2 {
                if plan[v].get(next_plan[v]) == Some(&t) {
                    next_plan[v] += 1;
                    self.due[v] = true;
                }
                if self.wakes[v].last() == Some(&t) {
                    self.wakes[v].pop();
                    self.due[v] = true;
                }
                if std::mem::take(&mut self.due[v]) && self.p.enabled[v] && t < self.p.hi_t && (stop_at_end || t <= stop_t) {
                    self.decide(s, v);
                }
            }
            if t >= self.p.hi_t {
                for (v, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    if self.rest[v][k] && !self.infl[v][k] {
                        self.cancel(v, k, true);
                    }
                }
            }
        }

        let (m0, ok0) = self.mkt_mid_now(0);
        let (m1, ok1) = self.mkt_mid_now(1);
        let mid_end = [m0, m1];
        let mut out = BranchOutcome {
            t_end: self.now,
            mtm_pnl: [0.0; 2],
            dq_yes: [0.0; 2],
            end_net: self.net,
            mid_end,
            mid_valid: [ok0, ok1],
            peak_cash: self.stat.peak_cash,
            end_spent: self.spent_net,
            fill_sh: [0.0; 2],
            taker_fee: self.stat.taker_fee,
            mk_sell_sh: self.stat.mk_sell_sh,
            n_fills: [self.fills[0].len() as i64, self.fills[1].len() as i64],
        };
        const PF_MAKER_REBATE: f64 = 0.25 * 0.02; // Predict.fun maker rebate on min(px, 1 - px), matching score.py
        for v in 0..2 {
            let m = mid_end[v];
            for fl in &self.fills[v] {
                if fl.k == 0 {
                    out.mtm_pnl[v] += fl.size * (m - fl.px);
                    out.dq_yes[v] += fl.size;
                } else {
                    out.mtm_pnl[v] += fl.size * ((1.0 - m) - fl.px);
                    out.dq_yes[v] -= fl.size;
                }
                if v == 0 && (fl.how == HOW_THROUGH || fl.how == HOW_QUEUE) {
                    out.mtm_pnl[0] += PF_MAKER_REBATE * fl.size * mn(fl.px, 1.0 - fl.px);
                }
                out.fill_sh[v] += fl.size;
            }
        }
        out
    }

    /// Replays the round while invoking `hook` right before each venue decision (after advancing `seen` and
    /// refilling venue 0's budget). The hook receives an immutable `BranchPoint` so any number of CRN
    /// counterfactual branches can be forked without perturbing the factual trajectory.
    fn run_with_hook<S, H>(&mut self, s: &mut S, asked: [&[i64]; 2], hook: &mut H)
    where
        S: Strategy + Clone,
        H: FnMut(&BranchPoint<'a, '_>, &mut S),
    {
        let plan = [self.plan(s, 0, asked[0]), self.plan(s, 1, asked[1])];
        let prints = self.f.pr_t;
        let (mut next_plan, mut next_print) = ([0usize; 2], [0usize; 2]);
        loop {
            let mut t = self.heap.peek().map_or(i64::MAX, |e| e.0.t);
            for v in 0..2 {
                let firsts = [prints[v].get(next_print[v]), plan[v].get(next_plan[v]), self.wakes[v].last()];
                t = firsts.into_iter().flatten().fold(t, |m, &x| m.min(x));
            }
            if t == i64::MAX || (t > self.p.hi_t && !self.busy()) {
                break;
            }
            self.now = t;
            for v in 0..2 {
                while prints[v].get(next_print[v]) == Some(&t) {
                    self.print(v, next_print[v]);
                    next_print[v] += 1;
                }
            }
            while self.heap.peek().is_some_and(|e| e.0.t <= t) {
                let e = self.heap.pop().unwrap().0;
                self.arrive(s, e);
            }
            for v in 0..2 {
                if plan[v].get(next_plan[v]) == Some(&t) {
                    next_plan[v] += 1;
                    self.due[v] = true;
                }
                if self.wakes[v].last() == Some(&t) {
                    self.wakes[v].pop();
                    self.due[v] = true;
                }
                if std::mem::take(&mut self.due[v]) && self.p.enabled[v] && t < self.p.hi_t {
                    self.site = v;
                    for u in 0..2 {
                        self.seen[v][u] = advance(self.f.t[u], self.seen[v][u], t - self.p.see[v][u]);
                    }
                    if self.seen[v][v] == 0 || self.seen[v][1] == 0 {
                        continue;
                    }
                    if v == 0 && self.p.use_bud {
                        self.bud_refill();
                    }
                    let pending_v1 = v == 0
                        && (self.due[1] || plan[1].get(next_plan[1]) == Some(&t) || self.wakes[1].last() == Some(&t));
                    {
                        let bp = BranchPoint {
                            core: self,
                            plan: &plan,
                            next_plan,
                            next_print,
                            v0: v,
                            t0: t,
                            pending_v1,
                        };
                        hook(&bp, s);
                    }
                    self.stat.decisions[v] += 1;
                    s.begin(self, v, t);
                    for k in 0..2 {
                        self.dirty[v][k] = self.infl[v][k];
                        if self.infl[v][k] {
                            continue;
                        }
                        let act = s.side(self, v, k, t);
                        if let Some(tr) = &mut self.trace {
                            let (code, px, size) = match act {
                                Action::Keep => (0.0, 0.0, 0.0),
                                Action::Cancel { must_go } => (if must_go { 1.0 } else { 2.0 }, 0.0, 0.0),
                                Action::Place { px, size } => (3.0, px, size),
                                Action::PlaceSell { px, size } => (4.0, px, size),
                            };
                            tr.push([t as f64, v as f64, k as f64, code, px, size]);
                        }
                        match act {
                            Action::Keep => {}
                            Action::Cancel { must_go } => self.cancel(v, k, must_go),
                            Action::Place { px, size } => self.place(v, k, px, size, false),
                            Action::PlaceSell { px, size } => self.place(v, k, px, size, true),
                        }
                    }
                }
            }
            if t >= self.p.hi_t {
                for (v, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    if self.rest[v][k] && !self.infl[v][k] {
                        self.cancel(v, k, true);
                    }
                }
            }
        }
        self.stat.end_abs_net = (self.net[0] + self.net[1]).abs();
        for v in 0..2 {
            self.stat.end_gross_sh[v] = self.pos[v][0] + self.pos[v][1];
            if !self.lats[v].is_empty() {
                self.stat.p99_lat[v] = p99(&mut self.lats[v]);
            }
        }
    }
}

/// Forced action on one side of the focal venue at the root of a CRN counterfactual branch.
#[derive(Clone, Copy, Debug)]
pub enum BranchAct {
    /// Post-only maker or cancel/keep action (`Action::Keep`, `Cancel`, `Place`, `PlaceSell`).
    Order(Action),
    /// Active taker order on `(v0, k)` leaving any resting quote untouched.
    Take(Taker),
    /// Cancel resting quote (if any and not in-flight) and fire a taker order on `(v0, k)`.
    CancelAndTake(Taker),
}

/// Exact exchange-truth outcome of a CRN counterfactual branch over `[t0, t_end]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BranchOutcome {
    pub t_end: i64,
    pub mtm_pnl: [f64; 2],
    pub dq_yes: [f64; 2],
    pub end_net: [f64; 2],
    pub mid_end: [f64; 2],
    pub mid_valid: [bool; 2],
    pub peak_cash: [f64; 2],
    pub end_spent: [f64; 2],
    pub fill_sh: [f64; 2],
    pub taker_fee: [f64; 2],
    pub mk_sell_sh: [f64; 2],
    pub n_fills: [i64; 2],
}

/// Immutable snapshot view right before venue `v0` executes its decision at `t0`.
/// Any number of branches forked from the same `BranchPoint` share exact Common Random Numbers (CRN).
pub struct BranchPoint<'a, 'p> {
    core: &'p Core<'a>,
    plan: &'p [Vec<i64>; 2],
    next_plan: [usize; 2],
    next_print: [usize; 2],
    pub v0: usize,
    pub t0: i64,
    pending_v1: bool,
}

impl<'a, 'p> BranchPoint<'a, 'p> {
    /// Borrow the strictly causal `Core` state as seen by site `v0` at `t0`.
    #[inline]
    pub fn core(&self) -> &Core<'a> {
        self.core
    }

    /// Fork and evaluate a CRN counterfactual branch with forced bilateral actions `forced = [yes_act, no_act]`,
    /// running `branch_strat` forward until `min(t0 + horizon_ms, hi_t)` (draining at `hi_t` if reached).
    pub fn eval_branch<S: Strategy>(&self, mut branch_strat: S, forced: [BranchAct; 2], horizon_ms: i64) -> BranchOutcome {
        let mut c = self.core.clone_for_branch();
        let stop_t = self.t0.saturating_add(horizon_ms.max(1)).min(c.p.hi_t);
        c.run_branch(
            &mut branch_strat,
            self.plan,
            self.next_plan,
            self.next_print,
            self.v0,
            forced,
            self.pending_v1,
            stop_t,
        )
    }
}

/// What the desk of venue `v` knows of its own venue; pairs are `[YES bid, NO bid]`.
macro_rules! own {
    ($($(#[$doc:meta])* $name:ident: $ty:ty),* $(,)?) => {
        impl Core<'_> {$(
            $(#[$doc])*
            #[inline]
            pub fn $name(&self, v: usize) -> $ty {
                self.$name[self.own(v)]
            }
        )*}
    };
}

own! {
    /// a quote rests
    rest: [bool; 2],
    /// the resting quote is a sale
    rest_is_sell: [bool; 2],
    /// a quote or a cancel is on its way
    infl: [bool; 2],
    /// the resting quote: price, size left, size it was posted with
    b: [f64; 2],
    s: [f64; 2],
    q0: [f64; 2],
    /// shares held and what they cost
    pos: [f64; 2],
    cost: [f64; 2],
    /// no quoting on this side before this time
    hold: [i64; 2],
    /// round trips: their moving average, and orders on their way
    lat_ewma: f64,
    in_flight: i64,
    /// a taker order is on its way; signed YES shares of all of them
    taker_infl: [bool; 2],
    taker_pend_yes: f64,
}

fn price_key(px: f64) -> i64 {
    (px * 10_000.0).round() as i64
}

/// `np.percentile(lats, 99)` (linear method).
fn p99(v: &mut [i64]) -> f64 {
    v.sort_unstable();
    let at = (v.len() - 1) as f64 * 0.99;
    let lo = at.floor() as usize;
    let (a, b, g) = (v[lo] as f64, v[(lo + 1).min(v.len() - 1)] as f64, at - at.floor());
    if g >= 0.5 { b - (b - a) * (1.0 - g) } else { a + (b - a) * g }
}

/// Replays the round described by `a` with strategy `s`. Fills go to the caller's buffers `o_pf_*` / `o_pm_*`, their
/// numbers to `n_fills`, the decision trace to `trace` / `n_trace`; the counters are returned.
pub fn run_engine<S: Strategy>(a: &Args, s: &mut S) -> Res<Stats> {
    let p = EP::from_args(a)?;
    let mut c = Core::new(Feed::from_args(a)?, Wire::from_args(a, &p)?, p);
    if S::STRICT_PARAMS {
        a.check_all_params_read()?;
    }
    c.trace = a.has("trace").then(Vec::new);
    if !c.f.t[0].is_empty() && !c.f.t[1].is_empty() {
        c.run(s, [a.i64s("pf_dec_t")?, a.i64s("pm_dec_t")?]);
    }
    for (v, pre) in ["o_pf", "o_pm"].iter().enumerate() {
        let f = &c.fills[v];
        a.put_i64(&format!("{pre}_t"), f.iter().map(|x| x.t))?;
        a.put_i64(&format!("{pre}_k"), f.iter().map(|x| x.k as i64))?;
        a.put_f64(&format!("{pre}_px"), f.iter().map(|x| x.px))?;
        a.put_f64(&format!("{pre}_f"), f.iter().map(|x| x.size))?;
        a.put_i64(&format!("{pre}_how"), f.iter().map(|x| x.how))?;
    }
    a.put_i64("n_fills", c.fills.iter().map(|f| f.len() as i64))?;
    if let Some(tr) = &c.trace {
        a.put_f64("trace", tr.iter().flatten().copied())?;
        a.put_i64("n_trace", [tr.len() as i64].into_iter())?;
    }
    Ok(c.stat)
}

/// Replays the round described by `a` with strategy `s` and a CRN rollout hook invoked right before every
/// decision (strictly non-perturbing to the factual trajectory).
pub fn run_engine_with_rollout<S, H>(a: &Args, s: &mut S, mut hook: H) -> Res<Stats>
where
    S: Strategy + Clone,
    H: FnMut(&BranchPoint<'_, '_>, &mut S),
{
    let p = EP::from_args(a)?;
    let mut c = Core::new(Feed::from_args(a)?, Wire::from_args(a, &p)?, p);
    if S::STRICT_PARAMS {
        a.check_all_params_read()?;
    }
    c.trace = a.has("trace").then(Vec::new);
    if !c.f.t[0].is_empty() && !c.f.t[1].is_empty() {
        c.run_with_hook(s, [a.i64s("pf_dec_t")?, a.i64s("pm_dec_t")?], &mut hook);
    }
    for (v, pre) in ["o_pf", "o_pm"].iter().enumerate() {
        let f = &c.fills[v];
        a.put_i64(&format!("{pre}_t"), f.iter().map(|x| x.t))?;
        a.put_i64(&format!("{pre}_k"), f.iter().map(|x| x.k as i64))?;
        a.put_f64(&format!("{pre}_px"), f.iter().map(|x| x.px))?;
        a.put_f64(&format!("{pre}_f"), f.iter().map(|x| x.size))?;
        a.put_i64(&format!("{pre}_how"), f.iter().map(|x| x.how))?;
    }
    a.put_i64("n_fills", c.fills.iter().map(|f| f.len() as i64))?;
    if let Some(tr) = &c.trace {
        a.put_f64("trace", tr.iter().flatten().copied())?;
        a.put_i64("n_trace", [tr.len() as i64].into_iter())?;
    }
    Ok(c.stat)
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
