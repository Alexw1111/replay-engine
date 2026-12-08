//! The replay engine: everything that is the venue and the wire, nothing that is a strategy.
//!
//! It owns the merged event stream, both books, the queue-position fill model, the latency model, orders in flight,
//! venue 0's order budget, cross-venue sync lag and the counters. A `Strategy` is asked, per venue decision and per
//! side, what it wants (`Action`); the engine turns that into an order or a cancel that lands later.
//!
//! Sides: k = 0 YES bid, 1 NO bid. Venues: v = 0 (`pf` in names) and v = 1 (`pm`); venue 1's YES mid is the fair
//! value both venues quote around, and only venue 0 has an order budget.

use crate::args::{Args, Res};
use crate::num::{bis, interp, level_size, mn, mx, rnd, EPS};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

pub const NEG: i64 = -1_000_000_000_000_000;
pub const ACT_CANCEL: i64 = 0;
pub const ACT_PLACE: i64 = 1;
pub const HOW_THROUGH: i64 = 0;
pub const HOW_QUEUE: i64 = 1;
pub const HOW_TAKER_HEDGE: i64 = 2;
pub const HOW_TAKER_ARB: i64 = 3;
pub const HOW_TAKER_PAIR: i64 = 4;

/// Exact live Predict.fun taker fee per share (`0.02 * min(p, 1-p) * fee_mult`).
#[inline(always)]
pub fn pf_taker_fee(px: f64, fee_mult: f64) -> f64 {
    0.02 * mn(px, 1.0 - px) * fee_mult
}

/// Exact live Polymarket crypto taker fee per share (`0.07 * p * (1-p) * fee_mult`).
#[inline(always)]
pub fn pm_taker_fee(px: f64, fee_mult: f64) -> f64 {
    0.07 * px * (1.0 - px) * fee_mult
}

/// Engine-tracked future-L2 real-fee taker IOC counters (kept separate from `N_G` for 100% ABI parity).
#[derive(Clone, Copy, Default)]
pub struct TakerStat {
    pub att: [i64; 2],
    pub fills: [i64; 2],
    pub sh: [f64; 2],
    pub fee: [f64; 2],
    pub hedge_fills: i64,
    pub arb_fills: i64,
    pub pair_fills: i64,
}

// engine counters (`Core::stat`); `+ v` where marked
pub const G_JOINS: usize = 0; // + v
pub const G_MOVES: usize = 2; // + v
pub const G_SWEEPS: usize = 4; // + v: fills while a cancel was in flight
pub const G_OPP_DIR: usize = 6;
pub const G_SAME_DIR: usize = 7;
pub const G_MAX_ABS_NET: usize = 8;
pub const G_END_ABS_NET: usize = 9;
pub const G_P99_LAT: usize = 10; // + v
pub const G_BUDGET_WAITS: usize = 12;
pub const G_BAD_ACTIONS: usize = 13; // a cancel with nothing resting, or a place on top of a resting quote
pub const N_G: usize = 14;
pub const ENGINE_STATS: [&str; N_G] = [
    "pf_joins", "pm_joins", "pf_moves", "pm_moves", "inflight_sweeps_pf", "inflight_sweeps_pm", "opp_dir_60s_pairs",
    "same_dir_10s_pairs", "max_abs_net", "end_abs_net", "p99_lat_pf", "p99_lat_pm", "pf_budget_waits", "bad_actions",
];
pub const ENGINE_FLOAT_STATS: [&str; 4] = ["max_abs_net", "end_abs_net", "p99_lat_pf", "p99_lat_pm"];

/// What a strategy wants for one side of one venue.
#[derive(Clone, Copy)]
pub enum Action {
    /// Leave the side as it is.
    Keep,
    /// Pull the resting quote. `must_go = false` is a re-price, which waits when the order budget is empty.
    Cancel { must_go: bool },
    /// Post a bid (only when nothing rests on this side).
    Place { px: f64, size: f64 },
}

pub trait Strategy {
    /// Once per venue decision, before the sides.
    fn begin(&mut self, c: &mut Core, v: usize, t: i64);
    /// Once per side that has nothing in flight.
    fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action;
    /// Venue `from`'s fill (signed YES shares) has just become visible at the other venue.
    fn on_net(&mut self, _c: &mut Core, _from: usize, _delta: f64) {}
}

/// Engine settings (`EP::from_args` lists the parameter names).
pub struct EP {
    pub tick: f64,
    pub min_size: f64,
    pub max_fair_spr: f64,
    pub mid_lo: f64,
    pub lo_t: i64,
    pub hi_t: i64,
    pub enabled: [bool; 2],
    pub q_cut: [f64; 2],
    pub replace_ms: [i64; 2],
    pub resched_after_cancel: [bool; 2],
    /// venue v's resting flags are relayed to the other venue (after the sync lag)
    pub relay_rest: [bool; 2],
    pub pf_bound: bool,
    // venue 0's order budget (token bucket; cancels inside one batch window share a token)
    pub use_bud: bool,
    pub bud_rate: f64,
    pub bud_cap: f64,
    pub bud_floor: f64,
    pub bud_batch: f64,
    // latency model: a fixed delay per venue, or (`lat_heavy`) draws from an empirical quantile table through
    // per-slot uniforms the caller supplies, shifted by orders in flight and by bursts, plus gateway queueing
    pub lat_heavy: bool,
    pub scalar: [i64; 2],
    pub sync_scalar: i64,
    pub hol: i64,
    pub c_hedge: [i64; 2],
    pub t_ref: i64,
    pub pf_base: f64,
    pub pm_scale: f64,
    pub sync_base: f64,
    pub sync_jit: f64,
    pub q_sh: f64,
    pub bn_sh: f64,
    // burst flag of the latency model: the move signal within 3 s is at or over its threshold
    pub use_mv: bool,
    pub mv_bp: f64,
}

impl EP {
    pub fn from_args(a: &Args) -> Res<EP> {
        Ok(EP {
            tick: a.f("tick")?,
            min_size: a.f("min_size")?,
            max_fair_spr: a.f("max_fair_spr")?,
            mid_lo: a.f("mid_lo")?,
            lo_t: a.i("lo_t")?,
            hi_t: a.i("hi_t")?,
            enabled: [a.on("use_pf")?, a.on("use_pm")?],
            q_cut: [a.f("pf_q_cut")?, a.f("pm_q_cut")?],
            replace_ms: [a.i("pf_replace_ms")?, a.i("pm_replace_ms")?],
            resched_after_cancel: [a.on("pf_resched")?, a.on("pm_resched")?],
            relay_rest: [a.on("pf_relay_rest")?, a.on("pm_relay_rest")?],
            pf_bound: a.on("pf_bound")?,
            use_bud: a.on("use_bud")?,
            bud_rate: a.f("bud_rate")?,
            bud_cap: a.f("bud_cap")?,
            bud_floor: a.f("bud_floor")?,
            bud_batch: a.f("bud_batch")?,
            lat_heavy: a.on("lat_heavy")?,
            scalar: [a.i("pf_scalar")?, a.i("pm_scalar")?],
            sync_scalar: a.i("sync_scalar")?,
            hol: a.i("hol")?,
            c_hedge: [a.i("pf_c_hedge")?, a.i("pm_c_hedge")?],
            t_ref: a.i("t_ref")?,
            pf_base: a.f("pf_base")?,
            pm_scale: a.f("pm_scale")?,
            sync_base: a.f("sync_base")?,
            sync_jit: a.f("sync_jit")?,
            q_sh: a.f("q_sh")?,
            bn_sh: a.f("bn_sh")?,
            use_mv: a.on("use_mv")?,
            mv_bp: a.f("mv_bp")?,
        })
    }
}

/// Market data of one round, borrowed from the caller.
pub struct Feed<'a> {
    /// book row times per venue; rows of `lv` levels, best first, per side
    pub t: [&'a [i64]; 2],
    pub px: [[&'a [f64]; 2]; 2],
    pub sz: [[&'a [f64]; 2]; 2],
    pub lv: [usize; 2],
    pub quiet: [&'a [u8]; 2],
    pub fyes: &'a [f64],
    pub fspr: &'a [f64],
    /// prints per venue: time, side whose bids they hit, price, size
    pub pr_t: [&'a [i64]; 2],
    pub pr_k: [&'a [i64]; 2],
    pub pr_px: [&'a [f64]; 2],
    pub pr_q: [&'a [f64]; 2],
    pub mv_t: &'a [i64],
    pub mv_sig: &'a [f64],
    pub mv_thr: &'a [f64],
    /// scheduled decision times per venue
    pub dec_t: [&'a [i64]; 2],
    /// latency uniforms per 250 ms slot (venue 0, venue 1, sync), and the quantile table they are read through
    pub u: [&'a [f64]; 3],
    pub lat_q: &'a [f64],
    pub lat_ms: &'a [f64],
}

impl<'a> Feed<'a> {
    pub fn from_args(a: &Args<'a>, p: &EP) -> Res<Self> {
        let t = [a.i64s("pf_t")?, a.i64s("pm_t")?];
        let px = [[a.f64s("pf_px0")?, a.f64s("pf_px1")?], [a.f64s("pm_px0")?, a.f64s("pm_px1")?]];
        let sz = [[a.f64s("pf_sz0")?, a.f64s("pf_sz1")?], [a.f64s("pm_sz0")?, a.f64s("pm_sz1")?]];
        let mut lv = [1usize; 2];
        for v in 0..2 {
            let n = t[v].len();
            lv[v] = if n > 0 { px[v][0].len() / n } else { 1 };
            for k in 0..2 {
                if lv[v] == 0 || px[v][k].len() != n * lv[v] || sz[v][k].len() != n * lv[v] {
                    return Err(format!("venue {v}: book arrays do not hold a whole number of levels per row"));
                }
            }
        }
        let f = Feed {
            t,
            px,
            sz,
            lv,
            quiet: [a.u8s("quiet0")?, a.u8s("quiet1")?],
            fyes: a.f64s("fyes")?,
            fspr: a.f64s("fspr")?,
            pr_t: [a.i64s("pf_pt")?, a.i64s("pm_tt")?],
            pr_k: [a.i64s("pf_pk")?, a.i64s("pm_tk")?],
            pr_px: [a.f64s("pf_pxp")?, a.f64s("pm_tpx")?],
            pr_q: [a.f64s("pf_pq")?, a.f64s("pm_tsz")?],
            mv_t: a.i64s("mv_t")?,
            mv_sig: a.f64s("mv_sig")?,
            mv_thr: a.f64s("mv_thr")?,
            dec_t: [a.i64s("pf_dec_t")?, a.i64s("pm_dec_t")?],
            u: [a.f64s("u_pf")?, a.f64s("u_pm")?, a.f64s("u_sy")?],
            lat_q: a.f64s("lat_q")?,
            lat_ms: a.f64s("lat_ms")?,
        };
        let same = |x: usize, y: usize, what: &str| if x == y { Ok(()) } else { Err(format!("{what}: lengths differ")) };
        same(f.quiet[0].len(), f.t[0].len(), "quiet0")?;
        same(f.quiet[1].len(), f.t[0].len(), "quiet1")?;
        same(f.fyes.len(), f.t[1].len(), "fyes")?;
        same(f.fspr.len(), f.t[1].len(), "fspr")?;
        for v in 0..2 {
            same(f.pr_k[v].len(), f.pr_t[v].len(), "print sides")?;
            same(f.pr_px[v].len(), f.pr_t[v].len(), "print prices")?;
            same(f.pr_q[v].len(), f.pr_t[v].len(), "print sizes")?;
        }
        same(f.mv_sig.len(), f.mv_t.len(), "mv_sig")?;
        if !f.mv_thr.is_empty() {
            same(f.mv_thr.len(), f.mv_t.len(), "mv_thr")?;
        }
        if p.lat_heavy {
            if f.u.iter().any(|u| u.len() != LAT_SLOTS) {
                return Err(format!("lat_heavy needs u_pf, u_pm, u_sy of {LAT_SLOTS} uniforms each"));
            }
            if f.lat_q.len() < 2 || f.lat_q.len() != f.lat_ms.len() {
                return Err("lat_heavy needs the quantile table lat_q / lat_ms".into());
            }
        }
        Ok(f)
    }
}

pub const LAT_SLOTS: usize = 16384;

/// Fill buffers owned by the caller.
pub struct Out {
    /// at most one fill per print
    pub cap: [usize; 2],
    pub t: [*mut i64; 2],
    pub k: [*mut i64; 2],
    pub px: [*mut f64; 2],
    pub f: [*mut f64; 2],
    pub how: [*mut i64; 2],
    pub n: [usize; 2],
}

impl Out {
    pub fn from_args(a: &Args) -> Res<Self> {
        let mut o = Out {
            cap: [0; 2],
            t: [std::ptr::null_mut(); 2],
            k: [std::ptr::null_mut(); 2],
            px: [std::ptr::null_mut(); 2],
            f: [std::ptr::null_mut(); 2],
            how: [std::ptr::null_mut(); 2],
            n: [0, 0],
        };
        for (v, pre) in ["o_pf", "o_pm"].iter().enumerate() {
            let (t, c0) = a.out_i64(&format!("{pre}_t"))?;
            let (k, c1) = a.out_i64(&format!("{pre}_k"))?;
            let (px, c2) = a.out_f64(&format!("{pre}_px"))?;
            let (f, c3) = a.out_f64(&format!("{pre}_f"))?;
            let (how, c4) = a.out_i64(&format!("{pre}_how"))?;
            o.cap[v] = c0.min(c1).min(c2).min(c3).min(c4);
            (o.t[v], o.k[v], o.px[v], o.f[v], o.how[v]) = (t, k, px, f, how);
        }
        Ok(o)
    }
}

#[derive(Clone, Copy)]
pub struct Ev {
    t: i64,
    seq: i64,
    kind: i64,
    k: usize,
    act: i64,
    px: f64,
    sz: f64,
    t_dec: i64,
    fee_mult: f64,
    depth_frac: f64,
    ttl_ms: i64,
}
impl PartialEq for Ev {
    fn eq(&self, o: &Self) -> bool {
        self.t == o.t && self.seq == o.seq
    }
}
impl Eq for Ev {}
impl PartialOrd for Ev {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ev {
    // min-heap on (t, seq): earliest first, then the order of scheduling
    fn cmp(&self, o: &Self) -> Ordering {
        o.t.cmp(&self.t).then(o.seq.cmp(&self.seq))
    }
}

/// Engine state. Indexed `[venue][side]` unless noted.
pub struct Core<'a> {
    pub f: Feed<'a>,
    pub p: EP,
    pub rest: [[bool; 2]; 2],
    pub infl: [[bool; 2]; 2],
    pub cinfl: [[bool; 2]; 2],
    pub dirty: [[bool; 2]; 2],
    /// resting bid, its remaining size, the queue ahead, the size it was posted with
    pub b: [[f64; 2]; 2],
    pub s: [[f64; 2]; 2],
    pub a: [[f64; 2]; 2],
    pub q0: [[f64; 2]; 2],
    pub pos: [[f64; 2]; 2],
    pub cost: [[f64; 2]; 2],
    pub spent: [f64; 2],
    pub trest: [[i64; 2]; 2],
    /// no quoting on this side before this time; the engine wakes the venue when an order lands inside a hold
    pub hold: [[i64; 2]; 2],
    /// venue v's resting flags as the other venue sees them
    pub rest_seen: [[bool; 2]; 2],
    /// venue v's signed YES net as the other venue sees it
    pub net_seen: [f64; 2],
    pub bud_tok: f64,
    bud_t: f64,
    bud_last_rm: f64,
    /// latest book row of each venue (-1 before the first)
    pub cur: [i64; 2],
    seq: i64,
    last_fill: [Option<(i64, usize)>; 2],
    lats: [Vec<i64>; 2],
    pub stat: [f64; N_G],
    pub lat_ewma: [f64; 2],
    pub lat_ring: [[f64; 8]; 2],
    lat_ridx: [i64; 2],
    gw_busy: [i64; 2],
    pub in_flight: [i64; 2],
    heap: BinaryHeap<Ev>,
    wakes: [HashSet<i64>; 2],
    /// optional decision trace, rows of `[t, v, k, code, px, size]` (code 0 keep, 1 cancel, 2 re-price, 3 place)
    trace: *mut f64,
    trace_cap: usize,
    pub n_trace: usize,
    /// future-L2 real-fee taker IOC state (strictly independent of resting maker `infl`)
    pub taker_infl: [[bool; 2]; 2],
    pub taker_pend_yes: [f64; 2],
    pub taker_stat: TakerStat,
    taker_consumed: [[HashMap<i64, (f64, i64)>; 2]; 2],
}

impl<'a> Core<'a> {
    pub fn new(f: Feed<'a>, p: EP) -> Self {
        let lat0 = [p.scalar[0] as f64, p.scalar[1] as f64];
        Core {
            rest: [[false; 2]; 2],
            infl: [[false; 2]; 2],
            cinfl: [[false; 2]; 2],
            dirty: [[false; 2]; 2],
            b: [[0.0; 2]; 2],
            s: [[0.0; 2]; 2],
            a: [[0.0; 2]; 2],
            q0: [[0.0; 2]; 2],
            pos: [[0.0; 2]; 2],
            cost: [[0.0; 2]; 2],
            spent: [0.0; 2],
            trest: [[0; 2]; 2],
            hold: [[NEG; 2]; 2],
            rest_seen: [[false; 2]; 2],
            net_seen: [0.0; 2],
            bud_tok: p.bud_cap,
            bud_t: p.lo_t as f64,
            bud_last_rm: -1e18,
            cur: [-1, -1],
            seq: 0,
            last_fill: [None, None],
            lats: [Vec::new(), Vec::new()],
            stat: [0.0; N_G],
            lat_ewma: lat0,
            lat_ring: [[lat0[0]; 8], [lat0[1]; 8]],
            lat_ridx: [0, 0],
            gw_busy: [NEG, NEG],
            in_flight: [0, 0],
            heap: BinaryHeap::with_capacity(64),
            wakes: [HashSet::new(), HashSet::new()],
            trace: std::ptr::null_mut(),
            trace_cap: 0,
            n_trace: 0,
            taker_infl: [[false; 2]; 2],
            taker_pend_yes: [0.0; 2],
            taker_stat: TakerStat::default(),
            taker_consumed: [[HashMap::new(), HashMap::new()], [HashMap::new(), HashMap::new()]],
            f,
            p,
        }
    }

    /// Record every side decision into `buf` (`cap` rows of 6); `n_trace` counts them all, also past `cap`.
    pub fn set_trace(&mut self, buf: *mut f64, cap: i64) {
        if !buf.is_null() && cap > 0 {
            self.trace = buf;
            self.trace_cap = cap as usize;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, t: i64, kind: i64, k: usize, act: i64, px: f64, sz: f64, t_dec: i64) {
        self.seq += 1;
        self.heap.push(Ev {
            t, seq: self.seq, kind, k, act, px, sz, t_dec,
            fee_mult: 1.0, depth_frac: 1.0, ttl_ms: 0,
        });
    }

    /// True if observed top ask at `obs_row` is already depleted within `deplete_ttl_ms`.
    #[allow(clippy::too_many_arguments)]
    pub fn is_ask_depleted(
        &self, v: usize, k: usize, obs_row: usize, ask_obs: f64, t_dec: i64,
        depth_frac: f64, deplete_ttl_ms: i64, min_sz_e: f64,
    ) -> bool {
        let key = (ask_obs * 10_000.0).round() as i64;
        if let Some(&(u_prev, t_prev)) = self.taker_consumed[v][k].get(&key) {
            if t_dec - t_prev < deplete_ttl_ms {
                let lv = self.f.lv[v];
                let top_sz = self.f.sz[v][1 - k][obs_row * lv];
                if top_sz * depth_frac - u_prev < min_sz_e {
                    return true;
                }
            }
        }
        false
    }

    /// Submit a future-L2 real-fee Taker IOC order on `(v, k)` at `t_dec`.
    /// Enforces per-side in-flight lock, PF order budget, and exact wire latency.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_taker_ioc(
        &mut self, v: usize, k: usize, t_dec: i64, limit_px: f64, qty: f64,
        tag_how: i64, fee_mult: f64, depth_frac: f64, deplete_ttl_ms: i64,
    ) -> bool {
        if self.taker_infl[v][k] {
            return false;
        }
        if v == 0 && self.p.use_bud {
            if self.bud_tok < 1.0 {
                return false;
            }
            self.bud_tok -= 1.0;
        }
        let lat_ms = self.order_lat(v, t_dec, false);
        self.taker_infl[v][k] = true;
        self.taker_pend_yes[v] += if k == 0 { qty } else { -qty };
        self.in_flight[v] += 1;
        self.taker_stat.att[v] += 1;
        self.seq += 1;
        self.heap.push(Ev {
            t: t_dec + lat_ms,
            seq: self.seq,
            kind: 18 + v as i64,
            k,
            act: tag_how,
            px: limit_px,
            sz: qty,
            t_dec,
            fee_mult,
            depth_frac,
            ttl_ms: deplete_ttl_ms,
        });
        true
    }

    /// Walk opposing bid levels at `cur[v]` to BUY token `k` as strict IOC up to `limit_px`,
    /// deducting 15s-TTL consumed L2 liquidity and exact live venue taker fees.
    fn walk_ioc_buy(
        &mut self, v: usize, k: usize, row: usize, need: f64, limit_px: f64,
        fee_mult: f64, depth_frac: f64, t_now: i64, deplete_ttl_ms: i64,
    ) -> (f64, f64, f64, f64) {
        if need <= EPS {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let lv = self.f.lv[v];
        let o = row * lv;
        let opp_px = &self.f.px[v][1 - k][o..o + lv];
        let opp_sz = &self.f.sz[v][1 - k][o..o + lv];
        let mut rem = need;
        let mut cost_ex = 0.0;
        let mut fees = 0.0;
        let cons = &mut self.taker_consumed[v][k];
        for j in 0..lv {
            if rem <= EPS {
                break;
            }
            let op = opp_px[j];
            let osz = opp_sz[j];
            if !op.is_finite() || op <= 0.0 || !osz.is_finite() || osz <= 0.0 {
                continue;
            }
            let ask_p = rnd(1.0 - op, 1e4);
            if !(0.01..=0.99).contains(&ask_p) {
                continue;
            }
            if ask_p > limit_px + EPS {
                break;
            }
            let key = (ask_p * 10_000.0).round() as i64;
            let mut used = 0.0;
            if let Some(&(u_prev, t_prev)) = cons.get(&key) {
                if t_now - t_prev < deplete_ttl_ms {
                    used = u_prev;
                } else {
                    cons.remove(&key);
                }
            }
            let avail = osz * depth_frac - used;
            if avail <= EPS {
                continue;
            }
            let tk = mn(rem, avail);
            let f_sh = if v == 0 { pf_taker_fee(ask_p, fee_mult) } else { pm_taker_fee(ask_p, fee_mult) };
            cost_ex += tk * ask_p;
            fees += tk * f_sh;
            rem -= tk;
            cons.insert(key, (used + tk, t_now));
        }
        let filled = need - rem;
        if filled <= EPS {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let eff_px = (cost_ex + fees) / filled;
        (filled, cost_ex, fees, eff_px)
    }

    /// A future-L2 Taker IOC reaches venue `v` at `e.t`.
    fn land_taker(&mut self, v: usize, e: Ev, out: &mut Out) -> Res<()> {
        let (t_ev, k) = (e.t, e.k);
        self.taker_infl[v][k] = false;
        self.taker_pend_yes[v] -= if k == 0 { e.sz } else { -e.sz };
        self.in_flight[v] = (self.in_flight[v] - 1).max(0);
        let dt_l = t_ev - e.t_dec;
        self.lat_ewma[v] = 0.75 * self.lat_ewma[v] + 0.25 * dt_l as f64;
        self.lat_ring[v][(self.lat_ridx[v] & 7) as usize] = dt_l as f64;
        self.lat_ridx[v] += 1;
        self.lats[v].push(dt_l);

        let cur = self.cur[v];
        if cur < 0 || t_ev > self.p.hi_t {
            return Ok(());
        }
        let (f, c_ex, fee_u, eff_px) = self.walk_ioc_buy(
            v, k, cur as usize, e.sz, e.px, e.fee_mult, e.depth_frac, t_ev, e.ttl_ms,
        );
        if f >= self.p.min_size - EPS {
            let n = out.n[v];
            if n >= out.cap[v] {
                return Err(format!("fill buffer of venue {v} too small (taker)"));
            }
            // SAFETY: `out`'s buffers hold `cap[v]` entries each (verified by `replay` contract)
            unsafe {
                *out.t[v].add(n) = t_ev;
                *out.k[v].add(n) = k as i64;
                *out.px[v].add(n) = eff_px;
                *out.f[v].add(n) = f;
                *out.how[v].add(n) = e.act;
            }
            out.n[v] = n + 1;
            let tot_c = c_ex + fee_u;
            self.spent[v] += tot_c;
            self.cost[v][k] += tot_c;
            self.pos[v][k] += f;
            self.taker_stat.fills[v] += 1;
            self.taker_stat.sh[v] += f;
            self.taker_stat.fee[v] += fee_u;
            match e.act {
                HOW_TAKER_HEDGE => self.taker_stat.hedge_fills += 1,
                HOW_TAKER_PAIR => self.taker_stat.pair_fills += 1,
                _ => self.taker_stat.arb_fills += 1,
            }
            let pf_n = self.pos[0][0] - self.pos[0][1];
            let pm_n = self.pos[1][0] - self.pos[1][1];
            self.stat[G_MAX_ABS_NET] = mx(self.stat[G_MAX_ABS_NET], (pf_n + pm_n).abs());
            if let Some((lt, lk)) = self.last_fill[1 - v] {
                if lk == k && (t_ev - lt) <= 10_000 {
                    self.stat[G_SAME_DIR] += 1.0;
                } else if lk != k && (t_ev - lt) <= 60_000 {
                    self.stat[G_OPP_DIR] += 1.0;
                }
            }
            self.last_fill[v] = Some((t_ev, k));
            self.sched(v, t_ev);
            let t_seen = t_ev + self.sync_lag(t_ev);
            self.push(t_seen, 12 + v as i64, 0, 0, if k == 0 { f } else { -f }, 0.0, 0);
        }
        Ok(())
    }

    /// Ask for a decision of venue `v` at `t_w` (once per time; nothing after the quoting window).
    pub fn sched(&mut self, v: usize, t_w: i64) {
        if t_w <= self.p.hi_t && self.wakes[v].insert(t_w) {
            self.push(t_w, 14 + v as i64, 0, 0, 0.0, 0.0, 0);
        }
    }

    fn is_bn_burst(&self, t_obs: i64) -> bool {
        if self.p.use_mv {
            let bi = bis(self.f.mv_t, t_obs) - 1;
            if bi >= 0 && t_obs - self.f.mv_t[bi as usize] <= 3000 {
                let th = if self.f.mv_thr.is_empty() { self.p.mv_bp } else { self.f.mv_thr[bi as usize] };
                if self.f.mv_sig[bi as usize].abs() >= th {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn slot_u(&self, which: usize, t_ms: i64) -> f64 {
        self.f.u[which][((t_ms - self.p.t_ref).div_euclid(250) & (LAT_SLOTS as i64 - 1)) as usize]
    }

    /// How long an order or a cancel sent at `t_dec` takes to reach venue `vi`.
    fn order_lat(&mut self, vi: usize, t_dec: i64, is_cancel: bool) -> i64 {
        if !self.p.lat_heavy {
            return self.p.scalar[vi];
        }
        let burst = self.is_bn_burst(t_dec);
        let u = self.slot_u(vi, t_dec);
        let hedge_ms = self.p.c_hedge[vi];
        let bn_sh = self.p.bn_sh;
        if is_cancel && hedge_ms > 0 {
            let add = if burst { bn_sh * 0.5 } else { 0.0 };
            let emp1 = interp(mn(0.998, u + add), self.f.lat_q, self.f.lat_ms);
            let u2 = self.slot_u(vi, t_dec + 1_999_750);
            let emp2 = interp(mn(0.998, u2 + add), self.f.lat_q, self.f.lat_ms);
            let (l1, l2) = if vi == 0 {
                (self.p.pf_base + emp1, hedge_ms as f64 + (self.p.pf_base + emp2))
            } else {
                (self.p.pm_scale * emp1, hedge_ms as f64 + (self.p.pm_scale * emp2))
            };
            let v = mn(l1, l2).round_ties_even() as i64;
            return v.min(6500).max(10);
        }
        let q_cnt = self.in_flight[vi].min(4);
        let u_eff = mn(0.998, u + self.p.q_sh * q_cnt as f64 + if burst { bn_sh } else { 0.0 });
        let emp_ms = interp(u_eff, self.f.lat_q, self.f.lat_ms);
        let raw_lat = if vi == 0 { self.p.pf_base + emp_ms } else { self.p.pm_scale * emp_ms };
        let hol_wait = (self.gw_busy[vi] - t_dec).max(0);
        let total_lat = raw_lat.round_ties_even() as i64 + hol_wait;
        self.gw_busy[vi] = self.gw_busy[vi].max(t_dec) + self.p.hol;
        total_lat.min(6500).max(10)
    }

    /// How long one venue's fill takes to become visible at the other.
    fn sync_lag(&self, t: i64) -> i64 {
        if !self.p.lat_heavy {
            return self.p.sync_scalar;
        }
        let burst = self.is_bn_burst(t);
        let u = mx(1e-6, 1.0 - self.slot_u(2, t));
        let jit = -self.p.sync_jit * u.ln() * if burst { 1.35 } else { 1.0 };
        mn(self.p.sync_base + jit, 1200.0).round_ties_even() as i64
    }

    /// The slowest of venue `vi`'s last 8 round trips.
    pub fn ring_max(&self, vi: usize) -> f64 {
        let mut m = self.lat_ring[vi][0];
        for j in 1..8 {
            if self.lat_ring[vi][j] > m {
                m = self.lat_ring[vi][j];
            }
        }
        m
    }

    /// The fair value (venue 1's YES mid) as known at `t_f`: `(usable, value, book row)`.
    pub fn fair_obs(&self, t_f: i64) -> (bool, f64, i64) {
        let idx = bis(self.f.t[1], t_f) - 1;
        if idx >= 0
            && t_f - self.f.t[1][idx as usize] <= 60_000
            && !(self.f.fspr[idx as usize] > self.p.max_fair_spr + EPS)
        {
            let val = self.f.fyes[idx as usize];
            if val.is_finite() && self.p.mid_lo - EPS <= val && val <= 1.0 - self.p.mid_lo + EPS {
                return (true, val, idx);
            }
        }
        (false, 0.0, idx)
    }

    /// Best bids `[YES, NO]` of venue `v` at book row `row`.
    #[inline]
    pub fn tops(&self, v: usize, row: usize) -> [f64; 2] {
        let o = row * self.f.lv[v];
        [self.f.px[v][0][o], self.f.px[v][1][o]]
    }

    fn bud_wait(&self, t_dec: i64) -> i64 {
        let w = ((1.0 - self.bud_tok) / self.p.bud_rate).ceil() as i64;
        t_dec + w.max(1)
    }

    /// An order or a cancel reaches venue `v`.
    fn land(&mut self, v: usize, e: Ev) {
        let (t_ev, k) = (e.t, e.k);
        let hi_t = self.p.hi_t;
        let tick = self.p.tick;
        self.infl[v][k] = false;
        self.cinfl[v][k] = false;
        self.in_flight[v] = (self.in_flight[v] - 1).max(0);
        let dt_l = t_ev - e.t_dec;
        self.lat_ewma[v] = 0.75 * self.lat_ewma[v] + 0.25 * dt_l as f64;
        self.lat_ring[v][(self.lat_ridx[v] & 7) as usize] = dt_l as f64;
        self.lat_ridx[v] += 1;
        self.lats[v].push(dt_l);
        let prev_r = self.rest[v][k];
        if self.rest[v][k] {
            self.rest[v][k] = false;
            self.stat[G_MOVES + v] += 1.0;
        }
        if e.act == ACT_CANCEL {
            if self.p.resched_after_cancel[v] && t_ev + self.p.replace_ms[v] <= hi_t {
                self.sched(v, t_ev + self.p.replace_ms[v]);
            }
        } else {
            let cur = self.cur[v];
            if cur >= 0 && e.sz >= self.p.min_size - EPS {
                let cur = cur as usize;
                let lv = self.f.lv[v];
                let o = self.f.px[v][1 - k][cur * lv];
                let opp = if o > 0.0 { o } else { 0.0 };
                let ask = if opp > 0.0 { rnd(1.0 - opp, 1e4) } else { 1.0 };
                let px_f = if e.px >= ask - EPS { rnd(mn(e.px, ask - tick), 1e4) } else { e.px };
                if px_f >= tick - EPS {
                    self.b[v][k] = px_f;
                    self.s[v][k] = e.sz;
                    self.q0[v][k] = e.sz;
                    self.a[v][k] = level_size(self.f.px[v][k], self.f.sz[v][k], lv, cur, px_f);
                    self.rest[v][k] = true;
                    self.trest[v][k] = t_ev.max(self.p.lo_t);
                    self.stat[G_JOINS + v] += 1.0;
                }
            }
            if (self.dirty[v][k] || t_ev < self.hold[v][k]) && t_ev <= hi_t {
                self.sched(v, t_ev);
            }
        }
        if self.p.relay_rest[v] && self.rest[v][k] != prev_r {
            let t_seen = t_ev + self.sync_lag(t_ev);
            let r = self.rest[v][k];
            self.push(t_seen, 16 + v as i64, k, r as i64, 0.0, 0.0, 0);
        }
    }

    /// A print against venue `v`'s resting quote on side `k`: `Some((price, size, how))` when it fills.
    fn on_print(&mut self, v: usize, t: i64, k: usize, x: f64, q: f64) -> Option<(f64, f64, i64)> {
        let hi_t = self.p.hi_t;
        if !self.rest[v][k] || t < self.trest[v][k] || t > hi_t {
            return None;
        }
        let b = self.b[v][k];
        let (f, how);
        if x < b - EPS {
            f = mn(self.s[v][k], q);
            how = HOW_THROUGH;
            self.a[v][k] = 0.0;
        } else if (x - b).abs() <= EPS {
            if self.a[v][k] >= q - EPS {
                self.a[v][k] -= q;
                return None;
            }
            f = mn(self.s[v][k], q - self.a[v][k]) * self.p.q_cut[v];
            how = HOW_QUEUE;
            self.a[v][k] = 0.0;
        } else {
            return None;
        }
        if !(f > EPS) {
            return None;
        }
        if self.cinfl[v][k] {
            self.stat[G_SWEEPS + v] += 1.0;
        }
        self.spent[v] += b * f;
        self.cost[v][k] += b * f;
        self.pos[v][k] += f;
        self.s[v][k] -= f;
        if self.s[v][k] < self.p.min_size - EPS {
            self.rest[v][k] = false;
            if self.p.relay_rest[v] {
                let t_seen = t + self.sync_lag(t);
                self.push(t_seen, 16 + v as i64, k, 0, 0.0, 0.0, 0);
            }
        }
        let pf_n = self.pos[0][0] - self.pos[0][1];
        let pm_n = self.pos[1][0] - self.pos[1][1];
        self.stat[G_MAX_ABS_NET] = mx(self.stat[G_MAX_ABS_NET], (pf_n + pm_n).abs());
        if let Some((lt, lk)) = self.last_fill[1 - v] {
            if lk == k && (t - lt) <= 10_000 {
                self.stat[G_SAME_DIR] += 1.0;
            } else if lk != k && (t - lt) <= 60_000 {
                self.stat[G_OPP_DIR] += 1.0;
            }
        }
        self.last_fill[v] = Some((t, k));
        if t <= hi_t {
            self.sched(v, t);
            let t_seen = t + self.sync_lag(t);
            self.push(t_seen, 12 + v as i64, 0, 0, if k == 0 { f } else { -f }, 0.0, 0);
        }
        Some((b, f, how))
    }
}

/// One decision of venue `v`: venue 0 needs both books, venue 1 its own.
fn decide<S: Strategy>(c: &mut Core, s: &mut S, v: usize, t: i64) {
    if !c.p.enabled[v] || c.cur[v] < 0 || c.cur[1] < 0 {
        return;
    }
    let use_bud = c.p.use_bud && v == 0;
    if use_bud {
        let dt = t as f64 - c.bud_t;
        if dt > 0.0 {
            c.bud_tok = mn(c.p.bud_cap, c.bud_tok + dt * c.p.bud_rate);
            c.bud_t = t as f64;
        }
    }
    s.begin(c, v, t);
    for k in 0..2usize {
        if c.infl[v][k] {
            c.dirty[v][k] = true;
            continue;
        }
        c.dirty[v][k] = false;
        let act = s.side(c, v, k, t);
        if c.trace_cap > 0 {
            if c.n_trace < c.trace_cap {
                let (code, px, size) = match act {
                    Action::Keep => (0.0, 0.0, 0.0),
                    Action::Cancel { must_go: true } => (1.0, 0.0, 0.0),
                    Action::Cancel { must_go: false } => (2.0, 0.0, 0.0),
                    Action::Place { px, size } => (3.0, px, size),
                };
                // SAFETY: the caller of `set_trace` owns `trace_cap` rows
                unsafe {
                    let r = std::slice::from_raw_parts_mut(c.trace.add(c.n_trace * 6), 6);
                    r.copy_from_slice(&[t as f64, v as f64, k as f64, code, px, size]);
                }
            }
            c.n_trace += 1;
        }
        match act {
            Action::Keep => {}
            Action::Cancel { must_go } => {
                if !c.rest[v][k] {
                    c.stat[G_BAD_ACTIONS] += 1.0;
                    continue;
                }
                if use_bud {
                    if !must_go && c.bud_tok < 1.0 {
                        c.stat[G_BUDGET_WAITS] += 1.0;
                        let tw = c.bud_wait(t);
                        c.sched(v, tw);
                        continue;
                    }
                    if t as f64 - c.bud_last_rm >= c.p.bud_batch || must_go {
                        c.bud_last_rm = t as f64;
                        c.bud_tok = mx(c.p.bud_floor, c.bud_tok - 1.0);
                    }
                }
                let lat_ms = c.order_lat(v, t, true);
                c.infl[v][k] = true;
                c.cinfl[v][k] = true;
                c.in_flight[v] += 1;
                c.push(t + lat_ms, 10 + v as i64, k, ACT_CANCEL, 0.0, 0.0, t);
            }
            Action::Place { px, size } => {
                if c.rest[v][k] {
                    c.stat[G_BAD_ACTIONS] += 1.0;
                    continue;
                }
                if use_bud {
                    if c.bud_tok < 1.0 {
                        c.stat[G_BUDGET_WAITS] += 1.0;
                        let tw = c.bud_wait(t);
                        c.sched(v, tw);
                        continue;
                    }
                    c.bud_tok -= 1.0;
                }
                let lat_ms = c.order_lat(v, t, false);
                c.infl[v][k] = true;
                c.cinfl[v][k] = false;
                c.in_flight[v] += 1;
                c.push(t + lat_ms, 10 + v as i64, k, ACT_PLACE, px, size, t);
            }
        }
    }
}

fn dyn_event<S: Strategy>(c: &mut Core, s: &mut S, e: Ev, out: &mut Out) -> Res<()> {
    match e.kind {
        10 | 11 => c.land((e.kind - 10) as usize, e),
        12 | 13 => {
            let from = (e.kind - 12) as usize;
            c.net_seen[from] += e.px;
            s.on_net(c, from, e.px);
            if c.p.enabled[1 - from] && e.t <= c.p.hi_t {
                decide(c, s, 1 - from, e.t);
            }
        }
        14 | 15 => {
            let v = (e.kind - 14) as usize;
            c.wakes[v].remove(&e.t);
            decide(c, s, v, e.t);
        }
        16 | 17 => c.rest_seen[(e.kind - 16) as usize][e.k] = e.act != 0,
        18 | 19 => c.land_taker((e.kind - 18) as usize, e, out)?,
        _ => {}
    }
    Ok(())
}

/// `np.percentile(lats, 99)` (linear method).
fn p99(v: &mut [i64]) -> f64 {
    v.sort_unstable();
    let n = v.len();
    let vi = (n - 1) as f64 * 0.99;
    let lo = vi.floor();
    let g = vi - lo;
    let lo = lo as usize;
    let a = v[lo] as f64;
    let b = v[if lo + 1 < n { lo + 1 } else { lo }] as f64;
    let d = b - a;
    if g >= 0.5 {
        b - d * (1.0 - g)
    } else {
        a + d * g
    }
}

/// Replays the round: book rows, prints and scheduled decisions of both venues merged by time (at equal times:
/// venue 0 book, venue 1 book, venue 0 print, venue 1 print, venue 0 decision, venue 1 decision), with orders
/// landing and wake-ups in between.
///
/// # Safety
/// `out`'s buffers must hold `cap` entries each.
pub unsafe fn replay<S: Strategy>(c: &mut Core, s: &mut S, out: &mut Out) -> Res<()> {
    if c.f.t[0].is_empty() || c.f.t[1].is_empty() {
        return Ok(());
    }
    let streams = [c.f.t[0], c.f.t[1], c.f.pr_t[0], c.f.pr_t[1], c.f.dec_t[0], c.f.dec_t[1]];
    let mut ev: Vec<(i64, u8, u32)> = Vec::with_capacity(streams.iter().map(|x| x.len()).sum());
    for (kind, ts) in streams.iter().enumerate() {
        ev.extend(ts.iter().enumerate().map(|(i, &t)| (t, kind as u8, i as u32)));
    }
    ev.sort_by_key(|e| (e.0, e.1)); // stable: equal (time, kind) keep their order
    for &(t, evk, i) in &ev {
        let i = i as usize;
        while let Some(top) = c.heap.peek() {
            if top.t > t {
                break;
            }
            let e = c.heap.pop().unwrap();
            dyn_event(c, s, e, out)?;
        }
        match evk {
            0 => {
                c.cur[0] = i as i64;
                if c.p.pf_bound {
                    for k in 0..2usize {
                        if c.rest[0][k] && c.a[0][k] > 0.0 && c.f.quiet[k][i] != 0 {
                            let ls = level_size(c.f.px[0][k], c.f.sz[0][k], c.f.lv[0], i, c.b[0][k]);
                            c.a[0][k] = mn(c.a[0][k], ls);
                        }
                    }
                }
            }
            1 => c.cur[1] = i as i64,
            2 | 3 => {
                let v = (evk - 2) as usize;
                let side = c.f.pr_k[v][i] as usize;
                if let Some((b, f, how)) = c.on_print(v, t, side, c.f.pr_px[v][i], c.f.pr_q[v][i]) {
                    let n = out.n[v];
                    if n >= out.cap[v] {
                        return Err(format!("fill buffer of venue {v} too small"));
                    }
                    *out.t[v].add(n) = t;
                    *out.k[v].add(n) = side as i64;
                    *out.px[v].add(n) = b;
                    *out.f[v].add(n) = f;
                    *out.how[v].add(n) = how;
                    out.n[v] = n + 1;
                }
            }
            4 => decide(c, s, 0, t),
            _ => decide(c, s, 1, t),
        }
    }
    c.stat[G_END_ABS_NET] = ((c.pos[0][0] - c.pos[0][1]) + (c.pos[1][0] - c.pos[1][1])).abs();
    for v in 0..2 {
        if !c.lats[v].is_empty() {
            let mut l = std::mem::take(&mut c.lats[v]);
            c.stat[G_P99_LAT + v] = p99(&mut l);
        }
    }
    Ok(())
}

/// The whole call for a strategy, also returning engine-tracked future-L2 taker IOC telemetry.
///
/// # Safety
/// As `Args::new`.
pub unsafe fn run_engine_with_taker<S: Strategy>(a: &Args, s: &mut S) -> Res<([f64; N_G], TakerStat)> {
    let ep = EP::from_args(a)?;
    let feed = Feed::from_args(a, &ep)?;
    let mut core = Core::new(feed, ep);
    let (tr, tr_len) = a.out_f64("trace")?;
    core.set_trace(tr, (tr_len / 6) as i64);
    let mut out = Out::from_args(a)?;
    replay(&mut core, s, &mut out)?;
    let (nf, nf_len) = a.out_i64("n_fills")?;
    if nf_len < 2 {
        return Err("`n_fills` buffer (2 integers) missing".into());
    }
    *nf = out.n[0] as i64;
    *nf.add(1) = out.n[1] as i64;
    let (nt, nt_len) = a.out_i64("n_trace")?;
    if nt_len > 0 {
        *nt = core.n_trace as i64;
    }
    Ok((core.stat, core.taker_stat))
}

/// The whole call for a strategy: settings, market data and buffers from `a`, the replay, the fill counts and the
/// trace count back into `n_fills` / `n_trace`. Returns the engine counters.
///
/// # Safety
/// As `Args::new`.
pub unsafe fn run_engine<S: Strategy>(a: &Args, s: &mut S) -> Res<[f64; N_G]> {
    Ok(run_engine_with_taker(a, s)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taker_fee_schedules_match_exchange_rules() {
        assert!((pf_taker_fee(0.50, 1.0) - 0.010).abs() < 1e-12);
        assert!((pf_taker_fee(0.20, 1.0) - 0.004).abs() < 1e-12);
        assert!((pf_taker_fee(0.80, 1.25) - 0.005).abs() < 1e-12);
        assert!((pm_taker_fee(0.50, 1.0) - 0.0175).abs() < 1e-12);
        assert!((pm_taker_fee(0.20, 1.0) - 0.0112).abs() < 1e-12);
        assert!((pm_taker_fee(0.50, 1.25) - 0.021875).abs() < 1e-12);
    }
}
