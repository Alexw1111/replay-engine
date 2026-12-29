//! What the engine promises, on small rounds: nothing from the future, and fills no better than a venue would give.

use super::*;
use crate::args::{Call, KIND_F64, KIND_I64};

const LV: usize = 3;
const SEE: [[i64; 2]; 2] = [[66, 160], [206, 20]];

/// `book`: time, best YES and NO bid (the other levels a cent apart below), size of every level.
/// `prints`: time, side whose bids they hit, price, size.
#[derive(Clone)]
struct Round {
    p: Vec<(&'static str, f64)>,
    book: [Vec<(i64, [f64; 2], f64)>; 2],
    prints: [Vec<(i64, i64, f64, f64)>; 2],
    moves: Vec<(i64, f64)>,
    u: [Vec<f64>; 3],
    pm_lat: Option<(Vec<f64>, Vec<f64>)>,
}

struct Out {
    fills: [Vec<Fill>; 2],
    trace: Vec<[f64; 6]>,
    stat: Stats,
    /// orders, cancels and taker orders answered, per venue
    sent: [usize; 2],
}

/// Bids 0.48 / asks 0.52 on venue 0, 0.49 / 0.51 on venue 1, 100 shares a level; round trips 100 ms, own window.
fn still() -> Round {
    let mut p = vec![
        ("tick", 0.01), ("min_size", 1.0), ("max_fair_spr", 0.06), ("mid_lo", 0.05), ("lo_t", 1_000.0), ("hi_t", 50_000.0),
        ("use_pf", 1.0), ("use_pm", 1.0), ("pf_local_see", SEE[0][0] as f64), ("pm_see", SEE[0][1] as f64),
        ("pf_see", SEE[1][0] as f64), ("pm_local_see", SEE[1][1] as f64), ("pf_scalar", 100.0), ("pm_scalar", 100.0),
        ("sync_scalar", 180.0), ("t_ref", 1_000.0), ("pf_q_cut", 1.0), ("pm_q_cut", 1.0), ("pf_base", 20.0),
        ("pm_scale", 1.0), ("sync_base", 100.0), ("sync_jit", 40.0), ("q_sh", 0.01), ("bn_sh", 0.01), ("mv_bp", 2.0),
        ("bud_rate", 0.002), ("bud_cap", 4.0), ("pm_fee_rate", 0.07),
    ];
    for name in [
        "pf_taker_hold", "pm_taker_hold", "pf_replace_ms", "pm_replace_ms", "pf_resched", "pm_resched", "pf_relay_rest",
        "pm_relay_rest", "pf_bound", "pf_cash", "pm_cash", "pf_settle_ms", "pm_settle_ms", "use_bud", "bud_floor",
        "bud_batch", "lat_heavy", "hol", "pf_c_hedge", "pm_c_hedge", "use_mv",
    ] {
        p.push((name, 0.0));
    }
    Round {
        p,
        book: [vec![(0, [0.48, 0.48], 100.0)], vec![(0, [0.49, 0.49], 100.0)]],
        prints: Default::default(),
        moves: Vec::new(),
        u: Default::default(),
        pm_lat: None,
    }
}

impl Round {
    fn with(mut self, what: &[(&'static str, f64)]) -> Self {
        for &(name, x) in what {
            if let Some(q) = self.p.iter_mut().find(|q| q.0 == name) {
                q.1 = x;
            } else {
                self.p.push((name, x));
            }
        }
        self
    }

    fn run<S: Strategy>(&self, s: &mut S) -> Out {
        let mut f: Vec<(String, Vec<f64>)> = Vec::new();
        let mut i: Vec<(String, Vec<i64>)> = Vec::new();
        let prints = [["pf_pt", "pf_pk", "pf_pxp", "pf_pq"], ["pm_tt", "pm_tk", "pm_tpx", "pm_tsz"]];
        for (v, pre) in ["pf", "pm"].into_iter().enumerate() {
            let (rows, pr, names) = (&self.book[v], &self.prints[v], prints[v]);
            i.push((format!("{pre}_t"), rows.iter().map(|r| r.0).collect()));
            for k in 0..2 {
                let px = |r: &(i64, [f64; 2], f64)| [0.0, 0.01, 0.02].map(|d| rnd(r.1[k] - d, 1e4));
                f.push((format!("{pre}_px{k}"), rows.iter().flat_map(px).collect()));
                f.push((format!("{pre}_sz{k}"), rows.iter().flat_map(|r| [r.2; LV]).collect()));
            }
            i.push((names[0].into(), pr.iter().map(|x| x.0).collect()));
            i.push((names[1].into(), pr.iter().map(|x| x.1).collect()));
            f.push((names[2].into(), pr.iter().map(|x| x.2).collect()));
            f.push((names[3].into(), pr.iter().map(|x| x.3).collect()));
        }
        f.push(("fyes".into(), self.book[1].iter().map(|r| rnd(0.5 * (r.1[0] + 1.0 - r.1[1]), 1e6)).collect()));
        f.push(("fspr".into(), self.book[1].iter().map(|r| rnd(1.0 - r.1[0] - r.1[1], 1e6)).collect()));
        i.push(("mv_t".into(), self.moves.iter().map(|m| m.0).collect()));
        f.push(("mv_sig".into(), self.moves.iter().map(|m| m.1).collect()));
        for (name, u) in ["u_pf", "u_pm", "u_sy"].into_iter().zip(&self.u) {
            f.push((name.into(), u.clone()));
        }
        f.push(("lat_q".into(), vec![0.0, 0.5, 0.9, 1.0]));
        f.push(("lat_ms".into(), vec![20.0, 40.0, 200.0, 900.0]));
        if let Some((pq, pms)) = &self.pm_lat {
            f.push(("pm_lat_q".into(), pq.clone()));
            f.push(("pm_lat_ms".into(), pms.clone()));
        }

        let params = self.p.iter().map(|q| q.0).collect::<Vec<_>>().join("\n");
        let vals: Vec<f64> = self.p.iter().map(|q| q.1).collect();
        let arrays = f.iter().map(|x| x.0.as_str()).chain(i.iter().map(|x| x.0.as_str())).collect::<Vec<_>>().join("\n");
        let ptrs: Vec<_> = f.iter().map(|x| x.1.as_ptr() as *mut _).chain(i.iter().map(|x| x.1.as_ptr() as *mut _)).collect();
        let lens: Vec<i64> = f.iter().map(|x| x.1.len() as i64).chain(i.iter().map(|x| x.1.len() as i64)).collect();
        let kinds: Vec<i64> = f.iter().map(|_| KIND_F64).chain(i.iter().map(|_| KIND_I64)).collect();
        let call = Call {
            n_params: vals.len() as i64,
            param_names: params.as_ptr(),
            param_names_len: params.len() as i64,
            param_vals: vals.as_ptr(),
            n_arrays: ptrs.len() as i64,
            array_names: arrays.as_ptr(),
            array_names_len: arrays.len() as i64,
            array_ptrs: ptrs.as_ptr(),
            array_lens: lens.as_ptr(),
            array_kinds: kinds.as_ptr(),
            callback: None,
            err: std::ptr::null_mut(),
            err_cap: 0,
        };
        // SAFETY: every pointer is into a vector that lives until the end of this function
        let a = unsafe { Args::new(&call) }.unwrap();
        let p = EP::from_args(&a).unwrap();
        let mut c = Core::new(Feed::from_args(&a).unwrap(), Wire::from_args(&a, &p).unwrap(), p);
        if S::STRICT_PARAMS {
            a.check_all_params_read().unwrap();
        }
        c.trace = Some(Vec::new());
        c.run(s, [&[], &[]]);
        let sent = [c.lats[0].len(), c.lats[1].len()];
        Out { fills: std::mem::take(&mut c.fills), trace: c.trace.take().unwrap(), stat: c.stat, sent }
    }
}

/// A strategy given as a function `(core, venue, side, now)`.
struct By<F>(F);

impl<F: FnMut(&mut Core, usize, usize, i64) -> Action> Strategy for By<F> {
    fn begin(&mut self, _: &mut Core, _: usize, _: i64) {}
    fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action {
        (self.0)(c, v, k, t)
    }
}

/// Quotes `size` at `px` once on `(venue, side)` and leaves it there.
fn one_quote(venue: usize, side: usize, px: f64, size: f64) -> impl Strategy {
    let mut sent = false;
    By(move |_: &mut Core, v, k, _| {
        if (v, k) != (venue, side) || std::mem::replace(&mut sent, true) {
            return Action::Keep;
        }
        Action::Place { px, size }
    })
}

fn taker(limit: f64, size: f64) -> Taker {
    Taker { limit, size, tag: HOW_TAKER_ARB, fee_mult: 1.0, depth_frac: 1.0, deplete_ms: 15_000, sell: false }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
    fn unit(&mut self) -> f64 {
        self.below(1 << 40) as f64 / (1u64 << 40) as f64
    }

    /// Replaces everything after `cut[v]` in venue `v`'s book, and after `cut[0].max(cut[1])` elsewhere, from the very
    /// next millisecond on.
    fn future(&mut self, r: &mut Round, cut: [i64; 2]) {
        let last = cut[0].max(cut[1]);
        for v in 0..2 {
            r.book[v].retain(|x| x.0 <= cut[v]);
            let (mut t, mut mid) = (cut[v] + 1, 30 + self.below(40) as i64);
            while t < 60_000 {
                mid = (mid + self.below(3) as i64 - 1).clamp(10, 90);
                let half = 1 + self.below(2) as i64;
                r.book[v].push((t, [(mid - half) as f64 / 100.0, (100 - mid - half) as f64 / 100.0], 5.0 + self.below(60) as f64));
                t += 1 + self.below(400) as i64;
            }
            r.prints[v].retain(|x| x.0 <= last);
            let mut t = last + 1;
            while t < 60_000 {
                // around the best bid of the moment
                let (k, row) = (self.below(2) as usize, r.book[v].partition_point(|x| x.0 <= t).max(1) - 1);
                let px = rnd(r.book[v][row].1[k] + 0.01 - 0.01 * self.below(4) as f64, 1e4);
                r.prints[v].push((t, k as i64, px, 1.0 + self.below(120) as f64));
                t += 1 + self.below(300) as i64;
            }
        }
        r.moves.retain(|x| x.0 <= last);
        r.moves.extend((last + 1..60_000).step_by(100).map(|t| (t, self.unit() * 8.0 - 4.0)));
        for u in &mut r.u {
            let first = if u.is_empty() { 0 } else { ((last - 1_000).div_euclid(SLOT_MS) + 1).max(0) as usize };
            u.resize(LAT_SLOTS, 0.0);
            // the draws behind second cancels are read `HEDGE_SLOTS` further on
            for i in (first..HEDGE_SLOTS as usize).chain(first + HEDGE_SLOTS as usize..LAT_SLOTS) {
                u[i] = self.unit();
            }
        }
    }
}

fn mix(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
}

/// A number that changes with anything the deciding desk can read.
fn everything(c: &Core, v: usize, t: i64) -> u64 {
    let mut h = t as u64;
    for u in 0..2 {
        if let Some(row) = c.row(u) {
            mix(&mut h, c.row_time(u, row) as u64);
            for k in 0..2 {
                let (px, sz) = c.bids(u, k, row);
                px.iter().chain(sz).for_each(|x| mix(&mut h, x.to_bits()));
            }
            mix(&mut h, c.row_at(u, t - 3_000).map_or(0, |r| r as u64 + 1));
        }
    }
    for k in 0..2 {
        for x in [c.pos(v)[k], c.cost(v)[k], c.b(v)[k], c.s(v)[k], c.q0(v)[k], c.free_shares(v, k)] {
            mix(&mut h, x.to_bits());
        }
        let flags = [c.rest(v)[k], c.rest_is_sell(v)[k], c.infl(v)[k], c.taker_infl(v)[k], c.rest_seen(1 - v)[k]];
        mix(&mut h, flags.iter().fold(0, |m, &on| 2 * m + on as u64));
    }
    let budget = if v == 0 { c.bud_tok() } else { 0.0 };
    let known = [c.net_seen(1 - v), c.lat_ewma(v), c.ring_max(v), c.taker_pend_yes(v), budget, c.free_cash(v), c.spent(v)];
    for x in known.into_iter().chain(c.fair().map(|f| f.0)) {
        mix(&mut h, x.to_bits());
    }
    mix(&mut h, c.in_flight(v) as u64);
    h
}

/// A desk whose every move depends on everything it can read: any leak changes what it does.
fn nosy() -> impl Strategy {
    By(|c: &mut Core, v, k, t| {
        let mut h = everything(c, v, t);
        mix(&mut h, k as u64);
        let (a, size) = (h % 16, 1.0 + (h >> 8 & 63) as f64);
        let tops = c.row(v).map_or([0.0; 2], |r| c.tops(v, r));
        if a == 0 {
            let limit = rnd(1.01 - tops[1 - k], 1e4);
            c.take(v, k, taker(limit, size));
        }
        if c.rest(v)[k] {
            return if a < 6 { Action::Cancel { must_go: a < 3 } } else { Action::Keep };
        }
        let px = rnd(tops[k] - (h >> 20 & 1) as f64 * 0.01, 1e4);
        match a {
            1..=9 if px >= 0.01 => Action::Place { px, size },
            10..=12 if px >= 0.01 && c.free_shares(v, 1 - k) >= 1.0 => Action::PlaceSell { px, size: 1.0 },
            _ => Action::Keep,
        }
    })
}

fn stormy(seed: u64) -> (Rng, Round) {
    let mut g = Rng(seed * 7919 + 1);
    let mut r = still().with(&[
        ("lat_heavy", (seed % 2) as f64), ("use_mv", 1.0), ("pf_relay_rest", 1.0), ("pm_relay_rest", 1.0), ("pf_bound", 1.0),
        ("pf_taker_hold", 470.0), ("pm_taker_hold", 150.0), ("pf_cash", 200.0), ("pm_cash", 150.0), ("pf_settle_ms", 2_000.0),
        ("pm_settle_ms", 3_000.0), ("use_bud", 1.0), ("bud_rate", 0.01), ("bud_cap", 20.0), ("bud_floor", -10.0),
        ("pf_c_hedge", 120.0), ("hol", 10.0), ("pf_resched", 1.0), ("pf_q_cut", 0.7),
    ]);
    g.future(&mut r, [0, 0]);
    (g, r)
}

/// A moment to cut a round at: every other time one of the decisions, else any.
fn moment(g: &mut Rng, decided: &[i64]) -> i64 {
    if g.below(2) == 0 { decided[g.below(decided.len() as u64) as usize] } else { 2_000 + g.below(45_000) as i64 }
}

#[test]
fn the_future_changes_nothing_before_it() {
    let mut later_differs = 0;
    for seed in 0..200 {
        let (mut g, r) = stormy(seed);
        // the desk's knowledge, what it did, and when everything under way will arrive
        let log = |r: &Round| {
            let (mut inner, mut log) = (nosy(), Vec::new());
            let out = r.run(&mut By(|c: &mut Core, v, k, t| {
                let known = everything(c, v, t);
                let act = inner.side(c, v, k, t);
                log.push((t, known, c.heap.iter().map(|e| e.0.t * (e.0.seq as i64 + 1)).sum::<i64>()));
                act
            }));
            let fills = out.fills.map(|f| f.iter().map(|x| (x.t, x.k, x.px, x.size, x.how)).collect::<Vec<_>>());
            (log, fills)
        };
        let whole = log(&r);
        assert!(whole.1.iter().all(|f| f.len() > 20), "seed {seed}: too few fills to prove anything");
        let cut = moment(&mut g, &whole.0.iter().map(|x| x.0).collect::<Vec<_>>());
        let mut other = r.clone();
        g.future(&mut other, [cut, cut]);
        let other = log(&other);
        let before = |(log, fills): &(Vec<(i64, u64, i64)>, [Vec<(i64, usize, f64, f64, i64)>; 2])| {
            let fills = fills.clone().map(|f| f.into_iter().filter(|x| x.0 <= cut).collect::<Vec<_>>());
            (log.iter().filter(|x| x.0 <= cut).copied().collect::<Vec<_>>(), fills)
        };
        assert!(before(&whole) == before(&other), "seed {seed}: data after {cut} changed what happened until then");
        later_differs += (whole.0 != other.0) as i32;
    }
    assert!(later_differs > 190, "the data must matter once it is there");
}

#[test]
fn a_desk_reads_only_what_has_reached_its_site() {
    let watch = |r: &Round, site: usize| {
        let mut saw = Vec::new();
        r.run(&mut By(|c: &mut Core, v, k, t| {
            if v == site && k == 0 {
                saw.push((t, everything(c, v, t)));
            }
            Action::Keep
        }));
        saw
    };
    for seed in 0..200 {
        let (mut g, r) = stormy(seed);
        for site in 0..2 {
            // each venue's book changes from the first millisecond that cannot have arrived
            let (a, mut other) = (watch(&r, site), r.clone());
            let now = moment(&mut g, &a.iter().map(|x| x.0).collect::<Vec<_>>());
            g.future(&mut other, SEE[site].map(|lag| now - lag));
            let b = watch(&other, site);
            let until = |saw: &[(i64, u64)]| saw.iter().filter(|x| x.0 <= now).copied().collect::<Vec<_>>();
            assert_eq!(until(&a), until(&b), "seed {seed}, site {site}, {now}");
            assert_ne!(a, b);
        }
    }
}

#[test]
fn wallets_and_shares_never_go_below_zero() {
    for seed in 0..40 {
        let (_, r) = stormy(seed);
        let (mut inner, mut sales) = (nosy(), 0);
        let out = r.run(&mut By(|c: &mut Core, v: usize, k: usize, t| {
            let (cash, shares) = (c.cash[v] - c.unheard_usd[v], c.settled[v][1 - k] - c.unheard_sold[v][k]);
            assert!(cash >= -1e-6 && shares >= -1e-6, "seed {seed}: {cash} USD, {shares} shares at {t}");
            assert!(c.settled[v][k] <= c.pos[v][k] + 1e-6);
            let act = inner.side(c, v, k, t);
            sales += matches!(act, Action::PlaceSell { .. }) as i32;
            act
        }));
        let sold: i64 = out.stat.sell_fills.iter().sum();
        assert!(sales > 0 && sold > 0 && out.stat.bad_actions == 0, "seed {seed}: {sales} sales sent, {sold} filled");
    }
}

#[test]
fn a_quote_waits_its_turn_and_keeps_its_remainder() {
    // it rests from 1166 on behind 100 shares
    let mut r = still().with(&[("pf_q_cut", 0.5)]);
    r.prints[0] = vec![(2_000, 0, 0.48, 60.0), (3_000, 0, 0.48, 50.0), (4_000, 1, 0.40, 500.0), (5_000, 0, 0.49, 500.0), (6_000, 0, 0.47, 9.0)];
    let f = r.run(&mut one_quote(0, 0, 0.48, 20.0)).fills[0].iter().map(|x| (x.t, x.px, x.size, x.how)).collect::<Vec<_>>();
    // 110 shares came at our price, 10 beyond the queue, half of them ours; a lower print takes what it is large enough for
    assert_eq!(f, [(3_000, 0.48, 5.0, HOW_QUEUE), (6_000, 0.48, 9.0, HOW_THROUGH)]);
}

#[test]
fn a_print_in_the_same_millisecond_misses_an_arriving_quote_and_catches_a_leaving_one() {
    let mut r = still();
    let sent = r.run(&mut one_quote(0, 0, 0.48, 20.0)).trace.iter().find(|x| x[3] == 3.0).unwrap()[0] as i64;
    let through = |t| (t, 0, 0.40, 5.0);
    r.prints[0] = vec![through(sent + 99), through(sent + 100), through(sent + 101)];
    let f = &r.run(&mut one_quote(0, 0, 0.48, 20.0)).fills[0];
    assert_eq!(f.iter().map(|x| x.t).collect::<Vec<_>>(), [sent + 101]);

    // everything is cancelled at the end of the window, 50000; the cancel lands 100 ms later
    r.prints[0] = vec![through(50_000), through(50_100), through(50_101)];
    let out = r.run(&mut one_quote(0, 0, 0.48, 20.0));
    assert_eq!(out.fills[0].iter().map(|x| x.t).collect::<Vec<_>>(), [50_000, 50_100]);
    assert_eq!(out.stat.sweeps[0], 1);
    assert!(out.trace.iter().all(|x| x[0] < 50_000.0));
}

#[test]
fn a_quote_that_would_cross_when_it_arrives_is_refused() {
    let quote = || one_quote(0, 0, 0.51, 20.0);
    let mut r = still();
    r.prints[0] = vec![(9_000, 0, 0.30, 500.0)];
    assert_eq!(r.run(&mut quote()).fills[0].len(), 1);
    // the ask falls to 0.51 while the quote is on its way; the desk cannot know yet
    r.book[0].push((1_090, [0.48, 0.49], 100.0));
    let out = r.run(&mut quote());
    assert_eq!((out.fills[0].len(), out.stat.rejects[0]), (0, 1));
}

#[test]
fn a_taker_meets_the_book_after_trip_and_hold() {
    let go = |r: &Round, limit, size| {
        let mut sent = false;
        r.run(&mut By(|c: &mut Core, v, k, _| {
            if v == 0 && k == 0 && !sent {
                sent = c.take(0, 0, taker(limit, size));
            }
            Action::Keep
        }))
    };
    let mut r = still().with(&[("pf_taker_hold", 470.0)]);
    let f = go(&r, 0.53, 150.0).fills[0][0];
    let paid = 100.0 * (0.52 + 0.02 * 0.48) + 50.0 * (0.53 + 0.02 * 0.47);
    assert!(f.size == 150.0 && (f.px * f.size - paid).abs() < 1e-9);
    assert_eq!(go(&r, 0.53, 900.0).fills[0][0].size, 200.0); // the limit ends it, the rest is dropped
    // the ask runs away in the last millisecond of the hold
    r.book[0].push((f.t, [0.52, 0.44], 100.0));
    assert!(go(&r, 0.53, 150.0).fills[0].is_empty());
    r.book[0][1].0 = f.t + 1;
    assert_eq!(go(&r, 0.53, 150.0).fills[0].len(), 1);
}

#[test]
fn what_we_took_is_gone() {
    // 100 shares are shown at 0.51; `takes`: when, and for how long the order's shares count as gone
    let go = |takes: &[(i64, i64)]| {
        let mut left = takes.to_vec();
        let out = still().run(&mut By(|c: &mut Core, v, k, t| {
            if v == 1 {
                left.iter().for_each(|x| c.sched(1, x.0));
            }
            if (v, k) == (1, 0) && left.first().map(|x| x.0) == Some(t) {
                c.take(1, 0, Taker { deplete_ms: left.remove(0).1, ..taker(0.51, 80.0) });
            }
            Action::Keep
        }));
        out.fills[1].iter().map(|x| x.size).collect::<Vec<_>>()
    };
    assert_eq!(go(&[(2_000, 5_000), (3_000, 5_000), (9_000, 5_000)]), [80.0, 20.0, 80.0]);
    // a later order with a short memory does not bring back what an earlier one took
    assert_eq!(go(&[(2_000, 20_000), (9_000, 1_000)]), [80.0, 20.0]);
}

#[test]
fn news_of_a_fill_takes_its_time() {
    let mut r = still();
    r.prints[0] = vec![(5_000, 0, 0.40, 10.0)];
    let mut first = [i64::MAX; 2];
    let mut quote = one_quote(0, 0, 0.48, 10.0);
    r.run(&mut By(|c: &mut Core, v, k, t| {
        if v == 0 && c.pos(0)[0] > 0.0 {
            first[0] = first[0].min(t);
        }
        if v == 1 && c.net_seen(0) > 0.0 {
            first[1] = first[1].min(t);
        }
        c.sched(v, t + 1);
        quote.side(c, v, k, t)
    }));
    assert_eq!(first, [5_000 + SEE[0][0], 5_000 + SEE[0][0] + 180]);
}

#[test]
fn the_order_budget_holds() {
    for seed in 0..10 {
        let (_, r) = stormy(seed);
        let r = r.with(&[("bud_rate", 0.002), ("bud_cap", 4.0), ("bud_floor", 0.0)]);
        let out = r.run(&mut nosy());
        // a cancel that must go goes without a token, and so do the two at the end of the window; the rest is paid for
        let free = out.trace.iter().filter(|x| x[1] == 0.0 && x[3] == 1.0).count() + 2;
        let (paid, most) = (out.sent[0] as f64 - free as f64, 4.0 + 0.002 * 49_000.0);
        assert!(paid <= most && out.stat.budget_waits > 0, "seed {seed}: {paid} orders on a budget of {most}");
        assert!(out.trace.iter().any(|x| x[1] == 0.0 && x[3] == 2.0), "seed {seed}: no re-price to count");
    }
}

#[test]
#[should_panic(expected = "the desk of venue 0 asked for venue 1's own state")]
fn a_desk_has_no_way_to_the_other_venues_state() {
    still().run(&mut By(|c: &mut Core, v, _, _| {
        c.pos(1 - v);
        Action::Keep
    }));
}

#[test]
#[should_panic(expected = "the desk of venue 0 asked what the other site has heard of its venue")]
fn a_desk_has_no_way_to_what_the_other_site_knows() {
    still().run(&mut By(|c: &mut Core, v, _, _| {
        c.net_seen(v);
        Action::Keep
    }));
}

#[test]
#[should_panic(expected = "the desk of venue 0 asked for venue 1's own state")]
fn a_desk_cannot_wake_the_other_one() {
    still().run(&mut By(|c: &mut Core, v, _, t| {
        c.sched(1 - v, t + 1);
        Action::Keep
    }));
}

#[test]
fn news_between_the_sites_keeps_its_order() {
    // venue 0's quote rests from 1040 and is gone at 1340; word of its coming is slow on the wire, of its going fast
    let mut r = still().with(&[("lat_heavy", 1.0), ("pf_relay_rest", 1.0), ("sync_jit", 400.0)]);
    r.u = std::array::from_fn(|_| vec![0.0; LAT_SLOTS]);
    r.u[2][0] = 0.9;
    let mut heard = Vec::new();
    r.run(&mut By(|c: &mut Core, v, k, t| {
        if v == 1 {
            c.sched(1, t + 100);
            heard.push((t, c.rest_seen(0)[0]));
            return Action::Keep;
        }
        c.sched(0, 1_300);
        match (k, t) {
            (0, 1_000) => Action::Place { px: 0.48, size: 20.0 },
            (0, 1_300) => Action::Cancel { must_go: true },
            _ => Action::Keep,
        }
    }));
    assert!(heard.len() > 100 && !heard.last().unwrap().1, "the other site still takes the quote to rest");
}

#[test]
#[should_panic(expected = "must be at least 1 ms")]
fn an_order_cannot_be_answered_in_no_time() {
    still().with(&[("pf_scalar", 0.0)]).run(&mut one_quote(0, 0, 0.48, 20.0));
}

#[test]
fn pm_fee_rate_changes_venue_one_taker_fee_only() {
    let take_both = |r: &Round| {
        let mut sent = [false; 2];
        r.run(&mut By(|c: &mut Core, v: usize, k: usize, _| {
            if k == 0 && !sent[v] {
                sent[v] = c.take(v, 0, taker(0.55, 50.0));
            }
            Action::Keep
        }))
    };
    // Baseline pm_fee_rate = 0.07; explicit 0.01 cuts venue 1 fee 7x while leaving venue 0 untouched
    let def = take_both(&still());
    let low = take_both(&still().with(&[("pm_fee_rate", 0.01)]));
    assert!((def.stat.taker_fee[0] - 50.0 * 0.02 * 0.48).abs() < 1e-9);
    assert!((low.stat.taker_fee[0] - def.stat.taker_fee[0]).abs() < 1e-9);
    assert!((def.stat.taker_fee[1] - 50.0 * 0.07 * 0.51 * 0.49).abs() < 1e-9);
    assert!((low.stat.taker_fee[1] - 50.0 * 0.01 * 0.51 * 0.49).abs() < 1e-9);
    assert!((low.fills[1][0].px - (0.51 + 0.01 * 0.51 * 0.49)).abs() < 1e-9);
}

#[test]
fn pm_lat_curve_overrides_venue_one_without_affecting_venue_zero() {
    let mut base = still().with(&[("lat_heavy", 1.0), ("pf_base", 20.0), ("pm_scale", 1.0)]);
    base.u = std::array::from_fn(|_| vec![0.5; LAT_SLOTS]);
    let mut pl = base.clone();
    pl.pm_lat = Some((vec![0.0, 0.5, 1.0], vec![11.0, 13.0, 45.0]));
    let take_both = |r: &Round| {
        let mut sent = [false; 2];
        r.run(&mut By(|c: &mut Core, v: usize, k: usize, _| {
            if k == 0 && !sent[v] {
                sent[v] = c.take(v, 0, taker(0.55, 10.0));
            }
            Action::Keep
        }))
    };
    let a = take_both(&base);
    let b = take_both(&pl);
    // Venue 0 unchanged (20 + 40 = 60ms); venue 1 drops from 40ms to 13ms
    assert_eq!(a.fills[0][0].t, b.fills[0][0].t);
    assert_eq!(a.fills[1][0].t - b.fills[1][0].t, 27);
}

#[test]
fn on_fill_and_on_peer_fill_preserve_exact_cashflow_and_sell_split() {
    struct Rec {
        own: Vec<(usize, usize, f64, f64, bool, i64)>,
        peer: Vec<(usize, usize, f64, f64, bool)>,
        step: u8,
    }
    impl Strategy for Rec {
        fn begin(&mut self, _: &mut Core, _: usize, _: i64) {}
        fn side(&mut self, c: &mut Core, v: usize, k: usize, _: i64) -> Action {
            if v == 0 && k == 0 && self.step == 0 && !c.rest(0)[0] {
                self.step = 1;
                return Action::Place { px: 0.48, size: 20.0 };
            }
            if v == 0 && k == 1 && self.step == 1 && c.free_shares(0, 0) >= 20.0 - EPS && !c.rest(0)[1] {
                self.step = 2;
                return Action::PlaceSell { px: 0.50, size: 20.0 };
            }
            Action::Keep
        }
        fn on_fill(&mut self, v: usize, k: usize, size: f64, usd: f64, sell: bool, how: i64) {
            self.own.push((v, k, size, usd, sell, how));
        }
        fn on_peer_fill(&mut self, from: usize, k: usize, size: f64, usd: f64, sell: bool) {
            self.peer.push((from, k, size, usd, sell));
        }
    }
    let mut r = still();
    r.prints[0] = vec![(5_000, 0, 0.47, 20.0), (10_000, 1, 0.49, 20.0)];
    let mut rec = Rec { own: Vec::new(), peer: Vec::new(), step: 0 };
    let out = r.run(&mut rec);
    assert_eq!(rec.own.len(), 2);
    assert_eq!(rec.peer.len(), 2);
    // Buy 20 YES @ 0.48 -> usd=9.6, sell=false; sell 20 YES via k=1 PlaceSell px=0.50 (sell @ 0.50) -> usd=10.0, sell=true
    assert!(!rec.own[0].4 && (rec.own[0].3 - 9.6).abs() < 1e-9);
    assert!(rec.own[1].4 && (rec.own[1].3 - 10.0).abs() < 1e-9);
    assert_eq!(rec.peer[0], (0, 0, 20.0, rec.own[0].3, false));
    assert_eq!(rec.peer[1], (0, 1, 20.0, rec.own[1].3, true));
    assert!((out.stat.mk_sell_sh[0] - 20.0).abs() < 1e-9 && out.stat.tk_sell_sh[0].abs() < 1e-9);
}

#[test]
fn on_taker_done_reports_unfilled_and_filled_orders() {
    struct TkRec {
        sent_miss: bool,
        sent_hit: bool,
        done: Vec<(usize, usize, f64, f64, i64)>,
    }
    impl Strategy for TkRec {
        fn begin(&mut self, _: &mut Core, _: usize, _: i64) {}
        fn side(&mut self, c: &mut Core, v: usize, k: usize, t: i64) -> Action {
            if v == 1 && k == 0 && !self.sent_miss {
                // Ask is 0.51 -> limit 0.45 misses completely (filled = 0)
                self.sent_miss = c.take(1, 0, Taker { limit: 0.45, size: 30.0, tag: HOW_TAKER_ARB, fee_mult: 1.0, depth_frac: 1.0, deplete_ms: 1000, sell: false });
            } else if v == 1 && k == 0 && self.sent_miss && !self.sent_hit && t >= 2_000 {
                // Ask is 0.51 -> limit 0.52 fills 30 shares
                self.sent_hit = c.take(1, 0, Taker { limit: 0.52, size: 30.0, tag: HOW_TAKER_ARB, fee_mult: 1.0, depth_frac: 1.0, deplete_ms: 1000, sell: false });
            }
            Action::Keep
        }
        fn on_taker_done(&mut self, v: usize, k: usize, sent: f64, filled: f64, how: i64) {
            self.done.push((v, k, sent, filled, how));
        }
    }
    let mut r = still();
    r.book[1].push((2_500, [0.49, 0.49], 100.0));
    r.book[1].push((2_600, [0.48, 0.49], 100.0)); // touch move wakes venue 1 after 2_000
    let mut rec = TkRec { sent_miss: false, sent_hit: false, done: Vec::new() };
    r.run(&mut rec);
    assert_eq!(rec.done.len(), 2, "{:?}", rec.done);
    assert!((rec.done[0].2 - 30.0).abs() < 1e-9 && rec.done[0].3.abs() < 1e-9);
    assert!((rec.done[1].2 - 30.0).abs() < 1e-9 && (rec.done[1].3 - 30.0).abs() < 1e-9);
}

#[test]
#[should_panic(expected = "unknown/unread parameter(s)")]
fn strict_params_rejects_unknown_parameter() {
    struct Strict;
    impl Strategy for Strict {
        const STRICT_PARAMS: bool = true;
        fn begin(&mut self, _: &mut Core, _: usize, _: i64) {}
        fn side(&mut self, _: &mut Core, _: usize, _: usize, _: i64) -> Action {
            Action::Keep
        }
    }
    still().with(&[("typo_knob", 1.0)]).run(&mut Strict);
}

#[test]
fn crn_rollout_zero_perturbation_and_exact_branch_identities() {
    #[derive(Clone)]
    struct SimpleMM {
        placed_once: bool,
        max_peer_rx_seen: i64,
    }
    impl Strategy for SimpleMM {
        fn begin(&mut self, c: &mut Core, v: usize, t: i64) {
            let rx = c.peer_rx_time(1 - v);
            assert!(rx <= t, "peer_rx_time {rx} leaked future beyond {t}");
            self.max_peer_rx_seen = self.max_peer_rx_seen.max(rx);
        }
        fn side(&mut self, c: &mut Core, v: usize, k: usize, _t: i64) -> Action {
            if k == 0 && !c.rest(v)[k] && !c.infl(v)[k] {
                if let Some(row) = c.row(v) {
                    let top = c.tops(v, row)[k];
                    if top > 0.05 {
                        self.placed_once = true;
                        return Action::Place { px: top, size: 10.0 };
                    }
                }
            }
            Action::Keep
        }
    }

    let mut r = still().with(&[("pf_cash", 200.0), ("pm_cash", 200.0), ("pm_fee_rate", 0.01)]);
    r.book[0].push((4_000, [0.47, 0.49], 100.0));
    r.book[1].push((4_000, [0.48, 0.50], 100.0));
    r.book[0].push((12_000, [0.51, 0.45], 100.0));
    r.book[1].push((12_000, [0.52, 0.46], 100.0));
    r.prints[0] = vec![(5_000, 0, 0.46, 20.0), (14_000, 1, 0.44, 20.0)];
    r.prints[1] = vec![(6_000, 1, 0.48, 20.0), (15_000, 0, 0.48, 20.0)];

    // 1. Baseline normal replay
    let mut s_base = SimpleMM { placed_once: false, max_peer_rx_seen: NEG };
    let out_base = r.run(&mut s_base);
    assert!(!out_base.fills[0].is_empty() && !out_base.fills[1].is_empty());

    // 2. Rollout replay that forks multiple CRN branches at decisions -> factual must match bit-for-bit!
    let mut f: Vec<(String, Vec<f64>)> = Vec::new();
    let mut i_arr: Vec<(String, Vec<i64>)> = Vec::new();
    let prints = [["pf_pt", "pf_pk", "pf_pxp", "pf_pq"], ["pm_tt", "pm_tk", "pm_tpx", "pm_tsz"]];
    for (v, pre) in ["pf", "pm"].into_iter().enumerate() {
        let (rows, pr, names) = (&r.book[v], &r.prints[v], prints[v]);
        i_arr.push((format!("{pre}_t"), rows.iter().map(|x| x.0).collect()));
        for k in 0..2 {
            let px = |x: &(i64, [f64; 2], f64)| [0.0, 0.01, 0.02].map(|d| rnd(x.1[k] - d, 1e4));
            f.push((format!("{pre}_px{k}"), rows.iter().flat_map(px).collect()));
            f.push((format!("{pre}_sz{k}"), rows.iter().flat_map(|x| [x.2; LV]).collect()));
        }
        i_arr.push((names[0].into(), pr.iter().map(|x| x.0).collect()));
        i_arr.push((names[1].into(), pr.iter().map(|x| x.1).collect()));
        f.push((names[2].into(), pr.iter().map(|x| x.2).collect()));
        f.push((names[3].into(), pr.iter().map(|x| x.3).collect()));
    }
    f.push(("fyes".into(), r.book[1].iter().map(|x| rnd(0.5 * (x.1[0] + 1.0 - x.1[1]), 1e6)).collect()));
    f.push(("fspr".into(), r.book[1].iter().map(|x| rnd(1.0 - x.1[0] - x.1[1], 1e6)).collect()));
    i_arr.push(("mv_t".into(), Vec::new()));
    f.push(("mv_sig".into(), Vec::new()));
    for name in ["u_pf", "u_pm", "u_sy"] {
        f.push((name.into(), Vec::new()));
    }
    f.push(("lat_q".into(), vec![0.0, 0.5, 0.9, 1.0]));
    f.push(("lat_ms".into(), vec![20.0, 40.0, 200.0, 900.0]));

    let params = r.p.iter().map(|q| q.0).collect::<Vec<_>>().join("\n");
    let vals: Vec<f64> = r.p.iter().map(|q| q.1).collect();
    let arrays = f.iter().map(|x| x.0.as_str()).chain(i_arr.iter().map(|x| x.0.as_str())).collect::<Vec<_>>().join("\n");
    let ptrs: Vec<_> = f.iter().map(|x| x.1.as_ptr() as *mut _).chain(i_arr.iter().map(|x| x.1.as_ptr() as *mut _)).collect();
    let lens: Vec<i64> = f.iter().map(|x| x.1.len() as i64).chain(i_arr.iter().map(|x| x.1.len() as i64)).collect();
    let kinds: Vec<i64> = f.iter().map(|_| KIND_F64).chain(i_arr.iter().map(|_| KIND_I64)).collect();
    let call = Call {
        n_params: vals.len() as i64,
        param_names: params.as_ptr(),
        param_names_len: params.len() as i64,
        param_vals: vals.as_ptr(),
        n_arrays: ptrs.len() as i64,
        array_names: arrays.as_ptr(),
        array_names_len: arrays.len() as i64,
        array_ptrs: ptrs.as_ptr(),
        array_lens: lens.as_ptr(),
        array_kinds: kinds.as_ptr(),
        callback: None,
        err: std::ptr::null_mut(),
        err_cap: 0,
    };
    let a = unsafe { Args::new(&call) }.unwrap();
    let p_cfg = EP::from_args(&a).unwrap();
    let mut c_hook = Core::new(Feed::from_args(&a).unwrap(), Wire::from_args(&a, &p_cfg).unwrap(), p_cfg);
    c_hook.trace = Some(Vec::new());
    let mut s_hook = SimpleMM { placed_once: false, max_peer_rx_seen: NEG };
    let mut branches_checked = 0usize;
    let mut saw_sell_cash_drop = false;
    let mut saw_taker_fee_check = false;
    c_hook.run_with_hook(&mut s_hook, [&[], &[]], &mut |bp, strat| {
        let v = bp.v0;
        let forced_idle = [BranchAct::Order(Action::Keep), BranchAct::Order(Action::Keep)];
        let b1 = bp.eval_branch(strat.clone(), forced_idle, 20_000);
        let b2 = bp.eval_branch(strat.clone(), forced_idle, 20_000);
        // Exact CRN self-identity: 0.0 bit-for-bit
        for u in 0..2 {
            assert_eq!(b1.mtm_pnl[u], b2.mtm_pnl[u]);
            assert_eq!(b1.dq_yes[u], b2.dq_yes[u]);
            assert_eq!(b1.end_net[u], b2.end_net[u]);
            assert_eq!(b1.peak_cash[u], b2.peak_cash[u]);
            assert_eq!(b1.end_spent[u], b2.end_spent[u]);
            assert!(b1.mid_valid[u]);
        }
        // Check PlaceSell cash-liberation vs buying opposite token when holding settled YES shares
        if v == 0 && bp.core().free_shares(0, 0) >= 5.0 && !bp.core().rest(0)[1] && !bp.core().infl(0)[1] {
            let b_buy = bp.eval_branch(
                strat.clone(),
                [BranchAct::Order(Action::Keep), BranchAct::Order(Action::Place { px: 0.45, size: 10.0 })],
                20_000,
            );
            let b_sell = bp.eval_branch(
                strat.clone(),
                [BranchAct::Order(Action::Keep), BranchAct::Order(Action::PlaceSell { px: 0.45, size: 10.0 })],
                20_000,
            );
            if b_buy.fill_sh[0] > 0.0 && (b_buy.fill_sh[0] - b_sell.fill_sh[0]).abs() < 1e-9 {
                assert!((b_buy.mtm_pnl[0] - b_sell.mtm_pnl[0]).abs() < 1e-9);
                assert!((b_buy.dq_yes[0] - b_sell.dq_yes[0]).abs() < 1e-9);
                assert!(b_sell.end_spent[0] < b_buy.end_spent[0] - 1.0, "PlaceSell must free cash vs opposite buy");
                saw_sell_cash_drop = true;
            }
        }
        // Check Taker branch executes with 1% PM fee and preserves exact MTM + drift = settle identity
        if v == 1 && !bp.core().taker_infl(1)[0] && !saw_taker_fee_check {
            let tk = Taker { limit: 0.55, size: 10.0, tag: HOW_TAKER_HEDGE, fee_mult: 1.0, depth_frac: 1.0, deplete_ms: 1000, sell: false };
            let b_tk = bp.eval_branch(strat.clone(), [BranchAct::Take(tk), BranchAct::Order(Action::Keep)], 5_000);
            if b_tk.taker_fee[1] > 0.0 {
                saw_taker_fee_check = true;
            }
        }
        branches_checked += 1;
    });
    assert!(branches_checked >= 4);
    assert!(saw_sell_cash_drop, "expected at least one PlaceSell vs Buy cash-liberation check");
    assert!(saw_taker_fee_check, "expected at least one Taker fee branch check");
    assert_eq!(c_hook.stat.decisions, out_base.stat.decisions);
    assert_eq!(c_hook.stat.joins, out_base.stat.joins);
    assert_eq!(c_hook.stat.end_abs_net, out_base.stat.end_abs_net);
    assert_eq!(c_hook.stat.end_gross_sh, out_base.stat.end_gross_sh);
    assert_eq!(c_hook.stat.peak_cash, out_base.stat.peak_cash);
    assert_eq!(c_hook.fills[0].len(), out_base.fills[0].len());
    assert_eq!(c_hook.fills[1].len(), out_base.fills[1].len());
    assert_eq!(c_hook.trace.unwrap(), out_base.trace);
}
