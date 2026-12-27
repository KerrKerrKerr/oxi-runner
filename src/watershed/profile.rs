//! Exclusive wall times for the sequential candidate loop. Each child charges
//! itself once, including on early rejection, and is subtracted from its parent.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Metric {
    wall: Duration,
    calls: u64,
    pixels: u64,
}

#[derive(Default)]
struct Totals {
    charged: Duration,
    phases: BTreeMap<&'static str, Metric>,
}

#[derive(Clone, Default)]
pub struct RouteProfile(Rc<RefCell<Totals>>);

pub(super) struct Scope {
    profile: RouteProfile,
    phase: &'static str,
    pixels: usize,
    started: Instant,
    previous: Duration,
}

impl RouteProfile {
    pub(super) fn scope(&self, phase: &'static str, pixels: usize) -> Scope {
        Scope {
            profile: self.clone(),
            phase,
            pixels,
            previous: self.0.borrow().charged,
            started: Instant::now(),
        }
    }

    pub(super) fn summary(&self, wall: Duration) -> String {
        use std::fmt::Write;
        let t = self.0.borrow();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mut line = format!(
            "exclusive wall={:.1}ms other={:.1}ms",
            ms(wall),
            ms(wall.saturating_sub(t.charged))
        );
        for (phase, m) in &t.phases {
            let _ = write!(line, " {phase}={:.1}ms/{}", ms(m.wall), m.calls);
            if m.pixels != 0 {
                let _ = write!(line, "/{}px", m.pixels);
            }
        }
        line
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed();
        let mut t = self.profile.0.borrow_mut();
        let own = elapsed.saturating_sub(t.charged - self.previous);
        t.charged += own;
        let m = t.phases.entry(self.phase).or_default();
        m.wall += own;
        m.calls += 1;
        m.pixels += self.pixels as u64;
    }
}

#[cfg(test)]
include!("profile_test.rs");
