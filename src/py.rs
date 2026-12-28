//! A strategy that lives on the caller's side (Python): the engine calls back once per venue decision, per side and
//! per cross-venue fill. For prototypes: the venue mechanics are exactly the ones a Rust strategy gets, the decisions
//! cost a callback each.
//!
//! Protocol (buffers owned by the caller, passed as arrays):
//!   `view`   what the desk knows, refreshed before every decision callback; the `hold` block is read back afterwards
//!   `act`    the side's answer: `[code, px, size]`, code 0 keep, 1 cancel (must go), 2 cancel (re-price), 3 place,
//!            4 place a sale
//!   `wakes`  decisions the strategy asks for: `[n, v1, t1, v2, t2, ...]`

use crate::args::{Args, Callback, Res};
use crate::engine::*;

const MAX_WAKES: usize = 8;
/// blocks of 4 = `[venue][side]`: rest, infl, b, s, q0, pos, cost, hold, rest_seen; then pairs per venue: net_seen,
/// row, lat_ewma, ring_max, in_flight; then bud_tok
const N_VIEW: usize = 47;
const VW_HOLD: usize = 28;
const VW_PAIRS: usize = 36;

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
        for vv in 0..2 {
            for kk in 0..2 {
                let block = [
                    c.rest[vv][kk] as i64 as f64, c.infl[vv][kk] as i64 as f64, c.b[vv][kk], c.s[vv][kk], c.q0[vv][kk],
                    c.pos[vv][kk], c.cost[vv][kk], c.hold[vv][kk] as f64, c.rest_seen[vv][kk] as i64 as f64,
                ];
                for (j, x) in block.into_iter().enumerate() {
                    w[4 * j + vv * 2 + kk] = x;
                }
            }
            let pairs = [
                c.net_seen[vv], c.row(vv).map_or(-1.0, |r| r as f64), c.lat_ewma[vv], c.ring_max(vv),
                c.in_flight[vv] as f64,
            ];
            for (j, x) in pairs.into_iter().enumerate() {
                w[VW_PAIRS + 2 * j + vv] = x;
            }
        }
        w[N_VIEW - 1] = c.bud_tok;
        *self.wakes = 0.0;
        if (self.cb)(what, v as i64, k as i64, t, 0.0) != 0 {
            self.failed = true;
            return false;
        }
        for vv in 0..2 {
            for kk in 0..2 {
                c.hold[vv][kk] = w[VW_HOLD + vv * 2 + kk] as i64;
            }
        }
        let wk = std::slice::from_raw_parts(self.wakes, 1 + 2 * MAX_WAKES);
        for j in 0..(wk[0] as usize).min(MAX_WAKES) {
            c.sched((wk[1 + 2 * j] as usize).min(1), wk[2 + 2 * j] as i64);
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
    if n_view != N_VIEW || n_act < 3 || n_wakes < 1 + 2 * MAX_WAKES {
        return Err(format!("`view` ({N_VIEW}), `act` (3) and `wakes` ({}) buffers needed", 1 + 2 * MAX_WAKES));
    }
    let mut s = Py { cb, view, act, wakes, failed: false };
    let stats = run_engine(a, &mut s)?;
    a.put_stats(&stats.rows())?;
    if s.failed {
        return Err("the strategy raised".into());
    }
    Ok(())
}
