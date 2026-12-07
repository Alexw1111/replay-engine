//! The C ABI: one struct of named scalars and named arrays, borrowed from the caller for the length of the call.
//! Everything is looked up by name, so the caller and a strategy only have to agree on names, never on a layout.

use std::collections::HashMap;
use std::ffi::c_void;

pub type Res<T> = Result<T, String>;

/// A strategy living on the caller's side: `(what, venue, side, t, x)`, non-zero return = it raised (see `py.rs`).
pub type Callback = unsafe extern "C" fn(i64, i64, i64, i64, f64) -> i32;

pub const KIND_F64: i64 = 0;
pub const KIND_I64: i64 = 1;
pub const KIND_U8: i64 = 2;

#[repr(C)]
pub struct Call {
    /// scalar settings: names joined by `\n`, one f64 each (integers and flags as f64, exact below 2^53)
    pub n_params: i64,
    pub param_names: *const u8,
    pub param_names_len: i64,
    pub param_vals: *const f64,
    /// arrays, inputs and output buffers alike: names joined by `\n`, then pointer / element count / kind each
    pub n_arrays: i64,
    pub array_names: *const u8,
    pub array_names_len: i64,
    pub array_ptrs: *const *mut c_void,
    pub array_lens: *const i64,
    pub array_kinds: *const i64,
    pub callback: Option<Callback>,
    /// the error message, NUL-terminated, when the call returns non-zero
    pub err: *mut u8,
    pub err_cap: i64,
}

pub struct Args<'a> {
    vals: &'a [f64],
    params: HashMap<&'a str, usize>,
    arrays: HashMap<&'a str, usize>,
    ptrs: &'a [*mut c_void],
    lens: &'a [i64],
    kinds: &'a [i64],
    pub callback: Option<Callback>,
}

unsafe fn names<'a>(p: *const u8, len: i64, n: i64, what: &str) -> Res<HashMap<&'a str, usize>> {
    let mut out = HashMap::new();
    if n <= 0 {
        return Ok(out);
    }
    let s = std::str::from_utf8(std::slice::from_raw_parts(p, len as usize)).map_err(|e| e.to_string())?;
    for (j, name) in s.split('\n').enumerate() {
        out.insert(name, j);
    }
    if out.len() != n as usize {
        return Err(format!("{} {what} names for {n} values (a name twice?)", out.len()));
    }
    Ok(out)
}

impl<'a> Args<'a> {
    /// # Safety
    /// Every pointer in `c` must be valid for the length given with it, for the lifetime of the result.
    pub unsafe fn new(c: &'a Call) -> Res<Self> {
        let n = c.n_arrays.max(0) as usize;
        Ok(Args {
            vals: if c.n_params > 0 { std::slice::from_raw_parts(c.param_vals, c.n_params as usize) } else { &[] },
            params: names(c.param_names, c.param_names_len, c.n_params, "parameter")?,
            arrays: names(c.array_names, c.array_names_len, c.n_arrays, "array")?,
            ptrs: if n > 0 { std::slice::from_raw_parts(c.array_ptrs, n) } else { &[] },
            lens: if n > 0 { std::slice::from_raw_parts(c.array_lens, n) } else { &[] },
            kinds: if n > 0 { std::slice::from_raw_parts(c.array_kinds, n) } else { &[] },
            callback: c.callback,
        })
    }

    pub fn f(&self, name: &str) -> Res<f64> {
        match self.params.get(name) {
            Some(&j) => Ok(self.vals[j]),
            None => Err(format!("missing parameter `{name}`")),
        }
    }

    pub fn i(&self, name: &str) -> Res<i64> {
        Ok(self.f(name)? as i64)
    }

    pub fn on(&self, name: &str) -> Res<bool> {
        Ok(self.f(name)? != 0.0)
    }

    /// The values of an index list made by `index!` (`F_PF_SIZE` reads parameter `pf_size`; with a `prefix`,
    /// `V_SIZE` reads `<prefix>_size`).
    pub fn dense(&self, consts: &[&str], prefix: &str) -> Res<Vec<f64>> {
        consts
            .iter()
            .map(|c| {
                let key = c[c.find('_').map_or(0, |j| j + 1)..].to_ascii_lowercase();
                self.f(&if prefix.is_empty() { key } else { format!("{prefix}_{key}") })
            })
            .collect()
    }

    fn arr(&self, name: &str, kind: i64) -> Res<(*mut c_void, usize)> {
        match self.arrays.get(name) {
            None => Ok((std::ptr::null_mut(), 0)),
            Some(&j) if self.kinds[j] != kind => {
                Err(format!("array `{name}` has element kind {}, expected {kind} (0 f64, 1 i64, 2 u8)", self.kinds[j]))
            }
            Some(&j) if self.ptrs[j].is_null() || self.lens[j] <= 0 => Ok((std::ptr::null_mut(), 0)),
            Some(&j) => Ok((self.ptrs[j], self.lens[j] as usize)),
        }
    }

    fn input<T>(&self, name: &str, kind: i64) -> Res<&'a [T]> {
        let (p, n) = self.arr(name, kind)?;
        // SAFETY: the caller of `new` vouches for pointer and length
        Ok(if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p as *const T, n) } })
    }

    /// An input array; empty when the caller did not pass it.
    pub fn f64s(&self, name: &str) -> Res<&'a [f64]> {
        self.input(name, KIND_F64)
    }

    pub fn i64s(&self, name: &str) -> Res<&'a [i64]> {
        self.input(name, KIND_I64)
    }

    pub fn u8s(&self, name: &str) -> Res<&'a [u8]> {
        self.input(name, KIND_U8)
    }

    /// An output buffer and its capacity; `(null, 0)` when the caller did not pass it.
    pub fn out_f64(&self, name: &str) -> Res<(*mut f64, usize)> {
        let (p, n) = self.arr(name, KIND_F64)?;
        Ok((p as *mut f64, n))
    }

    pub fn out_i64(&self, name: &str) -> Res<(*mut i64, usize)> {
        let (p, n) = self.arr(name, KIND_I64)?;
        Ok((p as *mut i64, n))
    }

    /// Hand back counters: values into `stat`, their names (joined by `\n`, floats marked `:f`) into `stat_names`.
    pub fn put_stats(&self, stats: &[(&str, f64)], floats: &[&str]) -> Res<()> {
        let (p, cap) = self.out_f64("stat")?;
        let (np, ncap) = self.arr("stat_names", KIND_U8)?;
        let text = stats
            .iter()
            .map(|(n, _)| if floats.contains(n) { format!("{n}:f") } else { n.to_string() })
            .collect::<Vec<_>>()
            .join("\n");
        if cap < stats.len() || ncap < text.len() + 1 {
            return Err("`stat` / `stat_names` buffers missing or too small".into());
        }
        // SAFETY: capacities checked above
        unsafe {
            for (j, (_, v)) in stats.iter().enumerate() {
                *p.add(j) = *v;
            }
            std::ptr::copy_nonoverlapping(text.as_ptr(), np as *mut u8, text.len());
            *(np as *mut u8).add(text.len()) = 0;
        }
        Ok(())
    }
}

/// Run `f` on the call's arguments; 0 on success, 1 with the message in `err` on an error or a panic.
///
/// # Safety
/// As `Args::new`.
pub unsafe fn entry(call: *const Call, f: impl FnOnce(&Args) -> Res<()>) -> i32 {
    let c = &*call;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&Args::new(c)?)));
    let msg = match r {
        Ok(Ok(())) => return 0,
        Ok(Err(m)) => m,
        Err(p) => match (p.downcast_ref::<&str>(), p.downcast_ref::<String>()) {
            (Some(s), _) => format!("panic: {s}"),
            (_, Some(s)) => format!("panic: {s}"),
            _ => "panic".to_string(),
        },
    };
    if !c.err.is_null() && c.err_cap > 0 {
        let n = msg.len().min(c.err_cap as usize - 1);
        std::ptr::copy_nonoverlapping(msg.as_ptr(), c.err, n);
        *c.err.add(n) = 0;
    }
    1
}

/// Sequential `usize` constants plus the list of their names, for parameters a strategy reads by index in its
/// hot path: `index!(F_NAMES, N_F; F_TICK, F_PF_SIZE);` then `let f = args.dense(F_NAMES, "")?; f[F_PF_SIZE]`.
#[macro_export]
macro_rules! index {
    ($names:ident, $n:ident; $($c:ident),* $(,)?) => {
        $crate::index!(@ 0usize; $($c),*);
        pub const $names: &[&str] = &[$(stringify!($c)),*];
        pub const $n: usize = $names.len();
    };
    (@ $i:expr; $c:ident $(, $r:ident)*) => {
        pub const $c: usize = $i;
        $crate::index!(@ $i + 1usize; $($r),*);
    };
    (@ $i:expr;) => {};
}
