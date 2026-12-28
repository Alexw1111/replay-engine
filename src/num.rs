//! Arithmetic that has to agree with CPython / numpy to the last bit, so a strategy prototyped in Python and its
//! Rust port make the same decisions.

pub const EPS: f64 = 1e-9;

/// Python's `max(a, b)`.
#[inline(always)]
pub fn mx(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's `min(a, b)`.
#[inline(always)]
pub fn mn(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// CPython's `round(x, n)` with `p = 10^n`: exact decimal rounding (ties to even), then the nearest double.
#[inline]
pub fn rnd(x: f64, p: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let neg = x.is_sign_negative();
    let a = if neg { -x } else { x };
    let y = a * p;
    let m = y.floor();
    let d = y - m - 0.5;
    let r = if d > 1e-6 {
        m + 1.0
    } else if d < -1e-6 {
        m
    } else {
        // near a tie: a * p = y + err exactly (Dekker), compared with m + 0.5 without rounding error
        let c = 134217729.0 * a;
        let ah = c - (c - a);
        let al = a - ah;
        let c = 134217729.0 * p;
        let bh = c - (c - p);
        let bl = p - bh;
        let err = ((ah * bh - y) + ah * bl + al * bh) + al * bl;
        let s = (y - (m + 0.5)) + err;
        if s > 0.0 {
            m + 1.0
        } else if s < 0.0 {
            m
        } else if m % 2.0 == 0.0 {
            m
        } else {
            m + 1.0
        }
    };
    let out = r / p;
    if neg {
        -out
    } else {
        out
    }
}

/// `bisect.bisect_right` on a sorted slice.
#[inline]
pub fn bis(a: &[i64], x: i64) -> i64 {
    let (mut lo, mut hi) = (0usize, a.len());
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if x < a[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo as i64
}

/// `np.interp(x, xs, ys)`, same formula.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if x > xs[n - 1] {
        return ys[n - 1];
    }
    if x < xs[0] {
        return ys[0];
    }
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if x < xs[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let j = lo - 1;
    if j == n - 1 || xs[j] == x {
        return ys[j];
    }
    let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
    slope * (x - xs[j]) + ys[j]
}

/// Shown size at `price` on one side of a book row (best first). A price below every shown level of a full row is
/// deeper than the snapshot: the queue ahead is unknown and taken as infinite.
pub fn level_size(px: &[f64], sz: &[f64], price: f64) -> f64 {
    let mut last = 0.0;
    for (&p, &s) in px.iter().zip(sz) {
        if !(p > 0.0 && p.is_finite()) || price > p + EPS {
            return 0.0;
        }
        if price >= p - EPS {
            return if s.is_finite() { s } else { 0.0 };
        }
        last = p;
    }
    if last > 0.0 { f64::INFINITY } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shown_size_at_a_price() {
        let (px, sz) = ([0.50, 0.49, 0.47], [10.0, 20.0, 30.0]);
        assert_eq!(level_size(&px, &sz, 0.51), 0.0); // better than the touch: nobody ahead
        assert_eq!(level_size(&px, &sz, 0.50), 10.0);
        assert_eq!(level_size(&px, &sz, 0.47), 30.0);
        assert_eq!(level_size(&px, &sz, 0.48), 0.0); // a gap between shown levels
        assert_eq!(level_size(&px, &sz, 0.40), f64::INFINITY); // below a full row
        assert_eq!(level_size(&[0.50, 0.49, 0.0], &sz, 0.40), 0.0); // the whole book is shown
        assert_eq!(level_size(&[0.0; 3], &sz, 0.40), 0.0);
    }
}
