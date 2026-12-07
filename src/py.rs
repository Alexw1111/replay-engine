//! A strategy that lives on the caller's side (Python): the engine calls back once per venue decision, per side
//! and per cross-venue fill. For prototypes: the venue mechanics are exactly the ones a Rust strategy gets, the
//! decisions cost a callback each.
//!
//! Protocol (buffers owned by the caller, passed as arrays):
//!   `view`   engine state, refreshed before every callback; the `hold` block is read back afterwards
//!   `act`    the side's answer: `[code, px, size]`, code 0 keep, 1 cancel (must go), 2 cancel (re-price), 3 place
//!   `wakes`  decisions the strategy asks for: `[n, v1, t1, v2, t2, ...]`, scheduled in order

use crate::args::{Args, Callback, Res};
use crate::engine::*;

pub const N_VIEW: usize = 53;
const MAX_WAKES: usize = 8;
// view blocks of 4 = [venue][side]: rest, infl, b, s, a, q0, pos, cost, hold, rest_seen; then pairs per venue
const VW_HOLD: usize = 32;
const VW_SPENT: usize = 40;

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
    unsafe fn call(&mut self, c: &mut Core, what: i64, v: usize, k: usize, t: i64, x: f64) -> bool {
        if self.failed {
            return false;
        }
        let w = std::slice::from_raw_parts_mut(self.view, N_VIEW);
        for vv in 0..2 {
            for kk in 0..2 {
                let o = vv * 2 + kk;
                w[o] = c.rest[vv][kk] as i64 as f64;
                w[4 + o] = c.infl[vv][kk] as i64 as f64;
                w[8 + o] = c.b[vv][kk];
                w[12 + o] = c.s[vv][kk];
                w[16 + o] = c.a[vv][kk];
                w[20 + o] = c.q0[vv][kk];
                w[24 + o] = c.pos[vv][kk];
                w[28 + o] = c.cost[vv][kk];
                w[VW_HOLD + o] = c.hold[vv][kk] as f64;
                w[36 + o] = c.rest_seen[vv][kk] as i64 as f64;
            }
            w[VW_SPENT + vv] = c.spent[vv];
            w[42 + vv] = c.net_seen[vv];
            w[44 + vv] = c.cur[vv] as f64;
            w[46 + vv] = c.lat_ewma[vv];
            w[48 + vv] = c.ring_max(vv);
            w[50 + vv] = c.in_flight[vv] as f64;
        }
        w[52] = c.bud_tok;
        *self.wakes = 0.0;
        if (self.cb)(what, v as i64, k as i64, t, x) != 0 {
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
        unsafe {
            self.call(c, 0, v, 0, t, 0.0);
        }
    }

    fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action {
        unsafe {
            if !self.call(c, 1, v, k, t, 0.0) {
                return Action::Keep;
            }
            let a = std::slice::from_raw_parts(self.act, 3);
            match a[0] as i64 {
                1 => Action::Cancel { must_go: true },
                2 => Action::Cancel { must_go: false },
                3 => Action::Place { px: a[1], size: a[2] },
                _ => Action::Keep,
            }
        }
    }

    fn on_net(&mut self, c: &mut Core, from: usize, delta: f64) {
        unsafe {
            self.call(c, 2, from, 0, 0, delta);
        }
    }
}

pub unsafe fn run(a: &Args) -> Res<()> {
    let cb = a.callback.ok_or("no strategy callback")?;
    let (view, n_view) = a.out_f64("view")?;
    let (act, n_act) = a.out_f64("act")?;
    let (wakes, n_wakes) = a.out_f64("wakes")?;
    if n_view != N_VIEW || n_act < 3 || n_wakes < 1 + 2 * MAX_WAKES {
        return Err(format!("`view` ({N_VIEW}), `act` (3) and `wakes` ({}) buffers needed", 1 + 2 * MAX_WAKES));
    }
    let mut s = Py { cb, view, act, wakes, failed: false };
    let g = run_engine(a, &mut s)?;
    let stats: Vec<(&str, f64)> = ENGINE_STATS.iter().copied().zip(g).collect();
    a.put_stats(&stats, &ENGINE_FLOAT_STATS)?;
    if s.failed {
        return Err("the strategy raised".into());
    }
    Ok(())
}
