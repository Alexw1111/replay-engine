//! Event-driven replay of quoting strategies on two venues of one binary market.
//!
//!   engine.rs  the venues and the wire: queue-position fills, latency, orders in flight, order budget, cash, what
//!              each desk knows when; the `Strategy` trait
//!   feed.rs    the recorded data, readable only up to what has reached the deciding site
//!   args.rs    the C ABI: named scalars and named arrays, nothing kept between calls
//!   num.rs     arithmetic that agrees with CPython / numpy to the last bit
//!   py.rs      a strategy on the caller's side, called back per decision (`replay_py`, used by the Python binding)
//!
//! A Rust strategy is a crate of its own: implement `engine::Strategy`, export a function that calls
//! `args::entry` and `engine::run_engine`, build it as a `cdylib`.

pub mod args;
pub mod engine;
pub mod feed;
pub mod num;
mod py;

/// Replays one round with a strategy behind `call.callback`. 0, or 1 with the message in `call.err`.
///
/// # Safety
/// Every pointer in `call` must be valid for the length given with it, for the whole call.
#[no_mangle]
pub unsafe extern "C" fn replay_py(call: *const args::Call) -> i32 {
    args::entry(call, py::run)
}

/// `round(x, n)` as the engine does it (`p = 10^n`), exported so it can be tested against CPython's.
#[no_mangle]
pub extern "C" fn replay_round(x: f64, p: f64) -> f64 {
    num::rnd(x, p)
}
