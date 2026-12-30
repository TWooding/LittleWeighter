//! Zero-allocation polyphase linear-phase FIR oversampling (1x / 2x / 4x)
//! for alias-free hard clipping and precision rectifier harmonics.

use std::f64::consts::PI;
use truce::prelude::*;

/// Oversampling factor for anti-aliased transformer ceiling and 2nd-harmonic rectifier processing.
#[derive(ParamEnum, Debug, Default)]
pub enum OversampleMode {
    #[name = "1x (Off)"]
    Off,
    #[name = "2x"]
    X2,
    #[default]
    #[name = "4x"]
    X4,
}

impl OversampleMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::X2, Self::X4];

    #[inline]
    #[must_use]
    pub const fn factor(self) -> usize {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X4 => 4,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "1x",
            Self::X2 => "2x",
            Self::X4 => "4x",
        }
    }

    /// Exact integer base-rate sample latency of the linear-phase conjugate polyphase FIR pair.
    #[inline]
    #[must_use]
    pub const fn latency_samples(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::X2 | Self::X4 => 7,
        }
    }
}

const TAPS: usize = 8;
const LATENCY: usize = TAPS - 1; // 7 base-rate samples

#[must_use]
fn build_polyphase_branch(frac_offset: f64) -> [f64; TAPS] {
    let center = 3.5 + frac_offset;
    let mut weights = [0.0_f64; TAPS];
    let mut sum = 0.0_f64;

    for (j, w) in weights.iter_mut().enumerate() {
        let x = j as f64 - center;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        let norm = ((j as f64 - center) / 4.0).clamp(-1.0, 1.0);
        let win = 0.42 + 0.5 * (PI * norm).cos() + 0.08 * (2.0 * PI * norm).cos();
        let val = sinc * win;
        *w = val;
        sum += val;
    }

    for w in &mut weights {
        *w /= sum;
    }
    weights
}

#[derive(Copy, Clone, Debug)]
pub struct PolyphaseTables {
    pub x2: [[f64; TAPS]; 2],
    pub x4: [[f64; TAPS]; 4],
}

impl Default for PolyphaseTables {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyphaseTables {
    #[must_use]
    pub fn new() -> Self {
        Self {
            x2: [build_polyphase_branch(0.25), build_polyphase_branch(-0.25)],
            x4: [
                build_polyphase_branch(0.375),
                build_polyphase_branch(0.125),
                build_polyphase_branch(-0.125),
                build_polyphase_branch(-0.375),
            ],
        }
    }
}

/// Zero-allocation per-channel polyphase FIR oversampler + 7-sample alignment delays.
#[derive(Copy, Clone, Debug)]
pub struct ChannelOversampler {
    up_hist: [f64; TAPS],
    down_hist: [[f64; TAPS]; 4],
    high_delay: [f64; LATENCY],
    low_delay: [f64; LATENCY],
    raw_delay: [f64; LATENCY],
    in_gain_delay: [f64; LATENCY],
    cursor: usize,
}

impl Default for ChannelOversampler {
    fn default() -> Self {
        Self {
            up_hist: [0.0; TAPS],
            down_hist: [[0.0; TAPS]; 4],
            high_delay: [0.0; LATENCY],
            low_delay: [0.0; LATENCY],
            raw_delay: [0.0; LATENCY],
            in_gain_delay: [1.0; LATENCY],
            cursor: 0,
        }
    }
}

impl ChannelOversampler {
    #[inline]
    pub fn reset(&mut self) {
        self.up_hist = [0.0; TAPS];
        self.down_hist = [[0.0; TAPS]; 4];
        self.high_delay = [0.0; LATENCY];
        self.low_delay = [0.0; LATENCY];
        self.raw_delay = [0.0; LATENCY];
        self.in_gain_delay = [1.0; LATENCY];
        self.cursor = 0;
    }

    /// Delays `(low_dry, high, raw_in, in_gain)` by the exact 7-sample FIR latency so crossover
    /// recombination, hard bypass, dry/wet Mix, and auto-gain `-IN TRIM` feedforward stay
    /// sample-aligned even during rapid `IN TRIM` automation.
    #[inline]
    #[must_use]
    pub fn delay_quad(
        &mut self,
        low: f64,
        high: f64,
        raw: f64,
        in_gain: f64,
    ) -> (f64, f64, f64, f64) {
        let d_low = self.low_delay[self.cursor];
        let d_high = self.high_delay[self.cursor];
        let d_raw = self.raw_delay[self.cursor];
        let d_gain = self.in_gain_delay[self.cursor];
        self.low_delay[self.cursor] = low;
        self.high_delay[self.cursor] = high;
        self.raw_delay[self.cursor] = raw;
        self.in_gain_delay[self.cursor] = in_gain;
        self.cursor += 1;
        if self.cursor >= LATENCY {
            self.cursor = 0;
        }
        (d_low, d_high, d_raw, d_gain)
    }

    #[inline]
    pub fn upsample<const R: usize>(
        &mut self,
        x: f64,
        branches: &[[f64; TAPS]; R],
        out: &mut [f64; R],
    ) {
        self.up_hist.copy_within(0..TAPS - 1, 1);
        self.up_hist[0] = x;

        for p in 0..R {
            let coeffs = &branches[p];
            let mut acc = 0.0_f64;
            for j in 0..TAPS {
                acc += coeffs[j] * self.up_hist[j];
            }
            out[p] = acc;
        }
    }

    #[inline]
    #[must_use]
    pub fn downsample<const R: usize>(
        &mut self,
        sub_samples: &[f64; R],
        branches: &[[f64; TAPS]; R],
    ) -> f64 {
        let mut total = 0.0_f64;

        for p in 0..R {
            let hist = &mut self.down_hist[p];
            hist.copy_within(0..TAPS - 1, 1);
            hist[0] = sub_samples[p];

            let coeffs = &branches[p];
            let mut branch_sum = 0.0_f64;
            for j in 0..TAPS {
                branch_sum += coeffs[TAPS - 1 - j] * hist[j];
            }
            total += branch_sum;
        }
        total / (R as f64)
    }
}
