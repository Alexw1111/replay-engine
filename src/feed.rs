//! The recorded data of one round, and the only ways a strategy may read it.
//!
//! Every time stamp is the venue's (or the signal's) own clock. A decision made at site `s` at time `now` may use a
//! row only once it has reached that site: `t + lag <= now`. `Feed` is private to the engine and `Series` applies the
//! lag itself, so a strategy has no way to index past what it could have seen.
//!
//! Sites and venues share their numbers: site 0 trades venue 0 (`pf`), site 1 trades venue 1 (`pm`).

use crate::args::{Args, Res};

/// How many rows of the sorted `ts` are at or before `x`, given that at least `n` are. Cheap when the answer is near
/// `n`, which it is for clocks that only move forward.
#[inline]
pub fn advance(ts: &[i64], mut n: usize, x: i64) -> usize {
    let len = ts.len();
    if n >= len || ts[n] > x {
        return n;
    }
    let mut step = 1;
    while n + step < len && ts[n + step] <= x {
        n += step;
        step <<= 1;
    }
    let hi = (n + step).min(len);
    n + ts[n..hi].partition_point(|&t| t <= x)
}

pub(crate) fn sorted(ts: &[i64], what: &str) -> Res<()> {
    if ts.windows(2).all(|w| w[0] <= w[1]) {
        Ok(())
    } else {
        Err(format!("{what}: times must not go backwards"))
    }
}

/// Books and prints of both venues, borrowed from the caller. Side 0 holds YES bids, side 1 NO bids.
#[derive(Clone, Copy)]
pub(crate) struct Feed<'a> {
    /// book row times per venue; rows of `lv` levels, best first, per side
    pub t: [&'a [i64]; 2],
    pub px: [[&'a [f64]; 2]; 2],
    pub sz: [[&'a [f64]; 2]; 2],
    pub lv: [usize; 2],
    /// the fair value and its spread, one per book row of venue 1
    pub fyes: &'a [f64],
    pub fspr: &'a [f64],
    /// prints per venue: time, side whose bids they hit, price, size
    pub pr_t: [&'a [i64]; 2],
    pub pr_k: [&'a [i64]; 2],
    pub pr_px: [&'a [f64]; 2],
    pub pr_q: [&'a [f64]; 2],
}

impl<'a> Feed<'a> {
    pub fn from_args(a: &Args<'a>) -> Res<Self> {
        let f = Feed {
            t: [a.i64s("pf_t")?, a.i64s("pm_t")?],
            px: [[a.f64s("pf_px0")?, a.f64s("pf_px1")?], [a.f64s("pm_px0")?, a.f64s("pm_px1")?]],
            sz: [[a.f64s("pf_sz0")?, a.f64s("pf_sz1")?], [a.f64s("pm_sz0")?, a.f64s("pm_sz1")?]],
            lv: [1, 1],
            fyes: a.f64s("fyes")?,
            fspr: a.f64s("fspr")?,
            pr_t: [a.i64s("pf_pt")?, a.i64s("pm_tt")?],
            pr_k: [a.i64s("pf_pk")?, a.i64s("pm_tk")?],
            pr_px: [a.f64s("pf_pxp")?, a.f64s("pm_tpx")?],
            pr_q: [a.f64s("pf_pq")?, a.f64s("pm_tsz")?],
        };
        let mut lv = [1usize; 2];
        for v in 0..2 {
            let n = f.t[v].len();
            if n > 0 {
                lv[v] = f.px[v][0].len() / n;
            }
            if lv[v] == 0 || (0..2).any(|k| f.px[v][k].len() != n * lv[v] || f.sz[v][k].len() != n * lv[v]) {
                return Err(format!("venue {v}: book arrays do not hold a whole number of levels per row"));
            }
            sorted(f.t[v], "book rows")?;
            sorted(f.pr_t[v], "prints")?;
            let m = f.pr_t[v].len();
            if f.pr_k[v].len() != m || f.pr_px[v].len() != m || f.pr_q[v].len() != m {
                return Err(format!("venue {v}: print arrays differ in length"));
            }
            if f.pr_k[v].iter().any(|k| !(0..2).contains(k)) {
                return Err(format!("venue {v}: print sides must be 0 or 1"));
            }
        }
        if f.fyes.len() != f.t[1].len() || f.fspr.len() != f.t[1].len() {
            return Err("`fyes` and `fspr` need one value per book row of venue 1".into());
        }
        Ok(Feed { lv, ..f })
    }

    /// Prices and sizes of one side of one book row, best first.
    #[inline]
    pub fn side(&self, v: usize, k: usize, row: usize) -> (&'a [f64], &'a [f64]) {
        let (o, n) = (row * self.lv[v], self.lv[v]);
        (&self.px[v][k][o..o + n], &self.sz[v][k][o..o + n])
    }

    /// Best bids `[YES, NO]`.
    #[inline]
    pub fn tops(&self, v: usize, row: usize) -> [f64; 2] {
        let o = row * self.lv[v];
        [self.px[v][0][o], self.px[v][1][o]]
    }
}

/// A strategy's own time series (signals, model outputs) with the lag at which each site sees it. Reads go by the
/// deciding site's clock, which moves forward; a read for an earlier moment still gets only what was there then.
#[derive(Clone)]
pub struct Series<'a> {
    t: &'a [i64],
    lag: [i64; 2],
    n: [usize; 2],
}

impl<'a> Series<'a> {
    pub fn new(t: &'a [i64], lag: [i64; 2], what: &str) -> Res<Self> {
        sorted(t, what)?;
        if lag.iter().any(|&l| l < 0) {
            return Err(format!("{what}: a site cannot see a value before it exists"));
        }
        Ok(Series { t, lag, n: [0, 0] })
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// The latest value site `s` has at `now`, no older than `max_age` ms.
    #[inline]
    pub fn at(&mut self, s: usize, now: i64, max_age: i64) -> Option<usize> {
        let seen = now - self.lag[s];
        self.n[s] = advance(self.t, self.n[s], seen);
        let mut n = self.n[s];
        if n > 0 && self.t[n - 1] > seen {
            n = self.t[..n].partition_point(|&t| t <= seen);
        }
        let i = n.checked_sub(1)?;
        (now - self.t[i] <= max_age).then_some(i)
    }

    /// The value in force `back` ms before the latest one site `s` can have at `now` (call `at` first).
    #[inline]
    pub fn before(&self, s: usize, now: i64, back: i64) -> Option<usize> {
        self.t[..self.n[s]].partition_point(|&t| t <= now - self.lag[s] - back).checked_sub(1)
    }

    pub fn lag(&self, s: usize) -> i64 {
        self.lag[s]
    }

    pub fn time(&self, i: usize) -> i64 {
        self.t[i]
    }

    /// Adds the times at which site `s` learns of the rows for which `on` holds.
    pub fn wakes(&self, s: usize, out: &mut Vec<i64>, on: impl Fn(usize) -> bool) {
        out.extend((0..self.t.len()).filter(|&i| on(i)).map(|i| self.t[i] + self.lag[s]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_counts_like_a_full_search() {
        let ts: Vec<i64> = (0..400).map(|i| (i * i) % 7 + i / 3 * 7).scan(0, |m, x| { *m = x.max(*m); Some(*m) }).collect();
        for x in -5..1000 {
            let want = ts.iter().filter(|&&t| t <= x).count();
            for n in [0, want / 2, want] {
                assert_eq!(advance(&ts, n, x), want);
            }
        }
    }

    #[test]
    fn a_series_is_seen_only_after_its_lag() {
        let t = [1000, 2000, 3000];
        let mut s = Series::new(&t, [0, 150], "x").unwrap();
        assert_eq!(s.at(0, 2000, 10_000), Some(1));
        assert_eq!(s.at(1, 2000, 10_000), Some(0));
        assert_eq!(s.at(1, 2150, 10_000), Some(1));
        assert_eq!(s.before(1, 2150, 1000), Some(0));
        assert_eq!(s.at(1, 9000, 1000), None);
        // asked about an earlier moment again, it does not answer with what came since
        assert_eq!(s.at(1, 2150, 10_000), Some(1));
        assert_eq!(s.at(1, 1100, 10_000), None);
        assert!(Series::new(&[2, 1], [0, 0], "x").is_err());
    }
}
