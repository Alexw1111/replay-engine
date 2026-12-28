//! A strategy that lives on the caller's side (Python): the engine calls back once per venue decision, per side and
//! per cross-venue fill. For prototypes: the venue mechanics are exactly the ones a Rust strategy gets, the decisions
//! cost a callback each.
//!
//! Protocol (buffers owned by the caller, passed as arrays):
//!   `view`   what the deciding desk knows, refreshed before every decision callback; the `hold` pair is read back
//!            afterwards
//!   `act`    the side's answer: `[code, px, size]`, code 0 keep, 1 cancel (must go), 2 cancel (re-price), 3 place,
//!            4 place a sale
//!   `wakes`  further decisions the desk asks for: `[n, t1, t2, ...]`

use crate::args::{Args, Callback, Res};
use crate::engine::*;

const MAX_WAKES: usize = 8;
/// Pairs `[side]` of the desk's own venue: rest, infl, b, s, q0, pos, cost, hold; the other venue's resting flags as
/// told; the latest book row of each venue the site has (NaN: none yet); then the other venue's net as told, lat_ewma,
/// ring_max, in_flight, bud_tok (infinite on venue 1, which has no order budget).
const N_VIEW: usize = 25;
const VW_HOLD: usize = 14;

struct Py {
    /// `(what, v, k, t, x)`: what 0 = begin, 1 = side, 2 = on_net (`v` = from, `x` = signed YES shares)
    cb: Callback,
    view: *mut f64,
    act: *mut f64,
    wakes: *mut f64,
    failed: bool,
}

impl Py {
    /// Refresh the view, call back, take the holds and the wake-ups. False once the strategy has raised.
    unsafe fn decide(&mut self, c: &mut Core, what: i64, v: usize, k: usize, t: i64) -> bool {
        if self.failed {
            return false;
        }
        let w = std::slice::from_raw_parts_mut(self.view, N_VIEW);
        let flags = |x: [bool; 2]| x.map(|on| on as i64 as f64);
        let pairs = [
            flags(c.rest(v)), flags(c.infl(v)), c.b(v), c.s(v), c.q0(v), c.pos(v), c.cost(v), c.hold(v).map(|t| t as f64),
            flags(c.rest_seen(1 - v)), [0, 1].map(|u| c.row(u).map_or(f64::NAN, |r| r as f64)),
        ];
        w[..20].copy_from_slice(pairs.as_flattened());
        let budget = if v == 0 { c.bud_tok() } else { f64::INFINITY };
        w[20..].copy_from_slice(&[c.net_seen(1 - v), c.lat_ewma(v), c.ring_max(v), c.in_flight(v) as f64, budget]);
        *self.wakes = 0.0;
        if (self.cb)(what, v as i64, k as i64, t, 0.0) != 0 {
            self.failed = true;
            return false;
        }
        for kk in 0..2 {
            c.set_hold(v, kk, w[VW_HOLD + kk] as i64);
        }
        let wk = std::slice::from_raw_parts(self.wakes, 1 + MAX_WAKES);
        for &at in &wk[1..1 + (wk[0] as usize).min(MAX_WAKES)] {
            c.sched(v, at as i64);
        }
        true
    }
}

impl Strategy for Py {
    fn begin(&mut self, c: &mut Core, v: usize, t: i64) {
        // SAFETY: `run` checked the buffers' sizes
        unsafe { self.decide(c, 0, v, 0, t) };
    }

    fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action {
        // SAFETY: as above
        let a = unsafe {
            if !self.decide(c, 1, v, k, t) {
                return Action::Keep;
            }
            std::slice::from_raw_parts(self.act, 3)
        };
        match a[0] as i64 {
            1 => Action::Cancel { must_go: true },
            2 => Action::Cancel { must_go: false },
            3 => Action::Place { px: a[1], size: a[2] },
            4 => Action::PlaceSell { px: a[1], size: a[2] },
            _ => Action::Keep,
        }
    }

    fn on_net(&mut self, from: usize, delta: f64) {
        // SAFETY: the callback touches no buffer of ours
        if !self.failed && unsafe { (self.cb)(2, from as i64, 0, 0, delta) } != 0 {
            self.failed = true;
        }
    }
}

pub fn run(a: &Args) -> Res<()> {
    let cb = a.callback.ok_or("no strategy callback")?;
    let (view, n_view) = a.out_f64("view")?;
    let (act, n_act) = a.out_f64("act")?;
    let (wakes, n_wakes) = a.out_f64("wakes")?;
    if n_view != N_VIEW || n_act < 3 || n_wakes < 1 + MAX_WAKES {
        return Err(format!("`view` ({N_VIEW}), `act` (3) and `wakes` ({}) buffers needed", 1 + MAX_WAKES));
    }
    let mut s = Py { cb, view, act, wakes, failed: false };
    let stats = run_engine(a, &mut s)?;
    a.put_stats(&stats.rows())?;
    if s.failed {
        return Err("the strategy raised".into());
    }
    Ok(())
}
