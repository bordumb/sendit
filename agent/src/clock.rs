//! Clocks that keep counting while the machine sleeps.

use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "linux")]
const STEADY: libc::clockid_t = libc::CLOCK_BOOTTIME;
#[cfg(not(target_os = "linux"))]
const STEADY: libc::clockid_t = libc::CLOCK_MONOTONIC;

/// Seconds since an arbitrary start. Never goes backwards and includes sleep.
pub fn steady() -> f64 {
    let mut spec = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `spec` is a valid, writable timespec.
    unsafe { libc::clock_gettime(STEADY, &mut spec) };
    spec.tv_sec as f64 + spec.tv_nsec as f64 / 1e9
}

/// Seconds since 1970, for display and for surviving an agent restart.
pub fn wall() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
