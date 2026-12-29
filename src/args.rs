//! The C ABI: one struct of named scalars and named arrays, borrowed from the caller for the length of the call.
//! Everything is looked up by name, so the caller and a strategy only have to agree on names, never on a layout.

use crate::engine::Stat;
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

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
    read: Vec<Cell<bool>>,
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
        let vals = if c.n_params > 0 { std::slice::from_raw_parts(c.param_vals, c.n_params as usize) } else { &[] };
        let read = vec![Cell::new(false); vals.len()];
        Ok(Args {
            vals,
            params: names(c.param_names, c.param_names_len, c.n_params, "parameter")?,
            read,
            arrays: names(c.array_names, c.array_names_len, c.n_arrays, "array")?,
            ptrs: if n > 0 { std::slice::from_raw_parts(c.array_ptrs, n) } else { &[] },
            lens: if n > 0 { std::slice::from_raw_parts(c.array_lens, n) } else { &[] },
            kinds: if n > 0 { std::slice::from_raw_parts(c.array_kinds, n) } else { &[] },
            callback: c.callback,
        })
    }

    pub fn f(&self, name: &str) -> Res<f64> {
        match self.params.get(name) {
            Some(&j) => {
                self.read[j].set(true);
                Ok(self.vals[j])
            }
            None => Err(format!("missing parameter `{name}`")),
        }
    }

    /// Rejects any parameter passed by the caller that neither the engine nor the strategy read.
    pub fn check_all_params_read(&self) -> Res<()> {
        let mut unread: Vec<&str> = self
            .params
            .iter()
            .filter_map(|(&name, &j)| (!self.read[j].get()).then_some(name))
            .collect();
        if unread.is_empty() {
            return Ok(());
        }
        unread.sort_unstable();
        Err(format!("unknown/unread parameter(s) rejected by compiled library: {}", unread.join(", ")))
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

    pub fn has(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    /// Number of values of an array; 0 when the caller did not pass it.
    pub fn len(&self, name: &str) -> usize {
        self.arrays.get(name).map_or(0, |&j| self.lens[j].max(0) as usize)
    }

    /// An output buffer and its capacity; `(null, 0)` when the caller did not pass it.
    pub fn out_f64(&self, name: &str) -> Res<(*mut f64, usize)> {
        let (p, n) = self.arr(name, KIND_F64)?;
        Ok((p as *mut f64, n))
    }

    fn put<T>(&self, name: &str, kind: i64, vals: impl Iterator<Item = T>) -> Res<()> {
        let (p, cap) = self.arr(name, kind)?;
        for (j, x) in vals.enumerate() {
            if j >= cap {
                return Err(format!("output buffer `{name}` missing or too small (holds {cap})"));
            }
            // SAFETY: the caller of `new` vouches for pointer and length, `j < cap`
            unsafe { (p as *mut T).add(j).write(x) };
        }
        Ok(())
    }

    /// Copies values into an output buffer; an error when they do not fit.
    pub fn put_f64(&self, name: &str, vals: impl Iterator<Item = f64>) -> Res<()> {
        self.put(name, KIND_F64, vals)
    }

    pub fn put_i64(&self, name: &str, vals: impl Iterator<Item = i64>) -> Res<()> {
        self.put(name, KIND_I64, vals)
    }

    /// Hand back counters: values into `stat`, their names (joined by `\n`, floats marked `:f`) into `stat_names`.
    pub fn put_stats(&self, stats: &[Stat]) -> Res<()> {
        let names: Vec<String> = stats.iter().map(|s| format!("{}{}", s.0, if s.2 { ":f" } else { "" })).collect();
        self.put_f64("stat", stats.iter().map(|s| s.1))?;
        self.put("stat_names", KIND_U8, names.join("\n").bytes().chain([0]))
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

/// Runs `n` calls as `entry` runs one, on `threads` threads (0: as many as the machine has), each thread taking the next
/// call nobody has taken yet, so long and short rounds even out. The calls share nothing but what their arrays share
/// (read-only). Returns how many failed, each with its message in its own `err`.
///
/// # Safety
/// As `entry`, for each of the `n` calls at `calls`.
pub unsafe fn entry_many(calls: *const Call, n: i64, threads: i64, f: impl Fn(&Args) -> Res<()> + Sync) -> i64 {
    let n = n.max(0) as usize;
    let threads = match threads {
        t if t > 0 => t as usize,
        _ => std::thread::available_parallelism().map_or(1, |x| x.get()),
    }
    .min(n);
    let (next, failed, base) = (AtomicUsize::new(0), AtomicI64::new(0), calls as usize);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        // SAFETY: `i < n`; the caller vouches for the calls
        if unsafe { entry((base as *const Call).add(i), |a| f(a)) } != 0 {
            failed.fetch_add(1, Ordering::Relaxed);
        }
    };
    if threads <= 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(work);
            }
        });
    }
    failed.into_inner()
}

/// Exports a strategy's `run` twice: `$one(call)` replays one round (0, or 1 with the message in `err`), `$many(calls,
/// n, threads)` replays `n` on all cores and returns how many failed (see `entry_many`).
#[macro_export]
macro_rules! export {
    ($one:ident, $many:ident, $run:path) => {
        /// # Safety
        /// Every pointer in `call` must be valid for the length given with it, for the whole call.
        #[no_mangle]
        pub unsafe extern "C" fn $one(call: *const $crate::args::Call) -> i32 {
            $crate::args::entry(call, |a| $run(a))
        }

        /// # Safety
        /// As the one-round entry, for each of the `n` calls at `calls`.
        #[no_mangle]
        pub unsafe extern "C" fn $many(calls: *const $crate::args::Call, n: i64, threads: i64) -> i64 {
            $crate::args::entry_many(calls, n, threads, |a| $run(a))
        }
    };
}

/// Deterministic 64-bit FNV-1a digest of sorted unique parameter names (used to catch stale `.so`/`.dll` ABI drift).
pub fn param_schema_hash(mut names: Vec<String>) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    names.sort();
    names.dedup();
    let mut h = FNV_OFFSET;
    for name in names {
        for &b in name.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        h ^= b'\n' as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Converts an `index!` constant list (`F_PF_SIZE` -> `pf_size`, with optional prefix) into its exact parameter names.
pub fn dense_param_names(consts: &[&str], prefix: &str) -> Vec<String> {
    consts
        .iter()
        .map(|c| {
            let key = c[c.find('_').map_or(0, |j| j + 1)..].to_ascii_lowercase();
            if prefix.is_empty() { key } else { format!("{prefix}_{key}") }
        })
        .collect()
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
