//! Result freshness — the safety rule that a stale inference result must not
//! drive a decision (e.g. a fall), encoded as code + tests rather than prose.
//!
//! The spec carries no frame index on purpose: a [`PerceptionNode`] declares
//! *what* to perceive, not *which frame* — the fabric runs it continuously and
//! stamps each result with the frame it ran on.  So `requested_frame` here is
//! **the brain's own stream cursor at the moment it read the slot** — the
//! latest frame index it had observed for that stream — judged against the
//! `frame_index` the slot's result carries.  Because inference has variable
//! latency, the result in the `(stream, model)` slot may lag the cursor the
//! brain holds.  [`frame_freshness`] turns that lag into an explicit verdict so
//! the control loop can refuse to act on a stale observation.
//!
//! [`PerceptionNode`]: super::PerceptionNode

/// How fresh a result is relative to the frame the brain asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Freshness {
    /// Result is for the requested frame or a newer one — act on it.
    Fresh,
    /// Result lags by `lag` frames but within the acceptable budget.
    Lagging {
        /// Frames behind the requested frame.
        lag: u32,
    },
    /// Result lags beyond the budget — **do not** drive a safety decision.
    Stale {
        /// Frames behind the requested frame.
        lag: u32,
    },
}

impl Freshness {
    /// `true` only when the result may drive a decision (`Fresh` or
    /// `Lagging` within budget).  `Stale` returns `false`.
    #[must_use]
    pub fn is_actionable(&self) -> bool {
        !matches!(self, Freshness::Stale { .. })
    }
}

/// Judge a result's `frame_index` against the frame the brain requested,
/// given the maximum acceptable lag in frames.
///
/// Frame indices are monotonic per stream, so a `result_frame` at or beyond
/// `requested_frame` is [`Freshness::Fresh`]; otherwise the lag is compared
/// against `max_lag`.
#[must_use]
pub fn frame_freshness(result_frame: u32, requested_frame: u32, max_lag: u32) -> Freshness {
    if result_frame >= requested_frame {
        return Freshness::Fresh;
    }
    let lag = requested_frame - result_frame;
    if lag <= max_lag {
        Freshness::Lagging { lag }
    } else {
        Freshness::Stale { lag }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_or_newer_frame_is_fresh() {
        assert_eq!(frame_freshness(100, 100, 3), Freshness::Fresh);
        assert_eq!(frame_freshness(101, 100, 3), Freshness::Fresh);
        assert!(frame_freshness(100, 100, 3).is_actionable());
    }

    #[test]
    fn lag_within_budget_is_actionable() {
        assert_eq!(frame_freshness(98, 100, 3), Freshness::Lagging { lag: 2 });
        assert!(frame_freshness(98, 100, 3).is_actionable());
    }

    #[test]
    fn lag_beyond_budget_is_stale_and_not_actionable() {
        assert_eq!(frame_freshness(90, 100, 3), Freshness::Stale { lag: 10 });
        assert!(!frame_freshness(90, 100, 3).is_actionable());
    }

    #[test]
    fn boundary_lag_equals_budget_is_lagging() {
        assert_eq!(frame_freshness(97, 100, 3), Freshness::Lagging { lag: 3 });
    }
}
