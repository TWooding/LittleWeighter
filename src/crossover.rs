//! 4th-order Linkwitz-Riley (`LR4`, 24 dB/oct) crossover, input High-Pass Filter, and
//! 1-pole AC coupling filters for Little Weighter.
//!
//! Summing `low + high` of a pair of cascaded 2nd-order Butterworth filters (LR4) gives an
//! all-pass magnitude response (`|H_lp(jw) + H_hp(jw)| == 1.0`) with zero crossover ripple
//! and `-6.02 dB` at `fc`.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use truce::prelude::*;

/// Stepped crossover frequency selector (`85, 100, 125, 200 Hz`).
#[derive(ParamEnum, Debug, Default)]
pub enum CrossoverFreq {
    #[name = "85 Hz"]
    Hz85,
    #[name = "100 Hz"]
    Hz100,
    #[name = "125 Hz"]
    Hz125,
    #[default]
    #[name = "200 Hz"]
    Hz200,
}

impl CrossoverFreq {
    pub const ALL: [Self; 4] = [Self::Hz85, Self::Hz100, Self::Hz125, Self::Hz200];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hz85 => "85",
            Self::Hz100 => "100",
            Self::Hz125 => "125",
            Self::Hz200 => "200",
        }
    }

    /// Calibrated analog corner frequencies `(fc_left, fc_right)` in Hz for Core A.
    #[inline]
    #[must_use]
    pub const fn calibrated_hz_lr(self) -> (f64, f64) {
        match self {
            Self::Hz85 => (85.72, 86.18),
            Self::Hz100 => (101.10, 101.62),
            Self::Hz125 => (122.68, 123.33),
            Self::Hz200 => (200.39, 201.43),
        }
    }

    /// Refined analog L/R corner frequencies `(fc_left, fc_right)` in Hz for Core B
    /// (`+0.86%` R/L spread restoring open stereo width and upper-bass clarity in `273–288 Hz`).
    #[inline]
    #[must_use]
    pub const fn calibrated_hz_lr_core_b(self) -> (f64, f64) {
        match self {
            Self::Hz85 => (85.435, 86.188),
            Self::Hz100 => (100.801, 101.652),
            Self::Hz125 => (122.339, 123.358),
            Self::Hz200 => (199.794, 201.544),
        }
    }

    /// Nominal symmetric corner frequency in Hz.
    #[inline]
    #[must_use]
    pub const fn nominal_hz(self) -> f64 {
        match self {
            Self::Hz85 => 85.0,
            Self::Hz100 => 100.0,
            Self::Hz125 => 125.0,
            Self::Hz200 => 200.0,
        }
    }
}

/// Zero-delay-feedback (TPT) 2nd-order State Variable Filter in `f64`.
///
/// Using `Q = 1/sqrt(2)` (Butterworth) and cascading two identical LP stages + two identical HP
/// stages yields an exact 4th-order Linkwitz-Riley (`LR4`) crossover with smooth coefficient
/// updates and zero numerical drift at low frequencies (`20–200 Hz` @ `44.1–192 kHz`).
#[derive(Copy, Clone, Debug, Default)]
struct SvfBiquad {
    ic1eq: f64,
    ic2eq: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
}

impl SvfBiquad {
    #[inline]
    fn set_with_q(&mut self, fc_hz: f64, q: f64, sample_rate: f64) {
        let clamped = fc_hz.clamp(10.0, 0.45 * sample_rate);
        let g = (PI * clamped / sample_rate).tan();
        let k = 1.0 / q.max(0.2);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        self.a1 = a1;
        self.a2 = a2;
        self.a3 = a3;
        self.k = k;
    }

    #[inline]
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline]
    fn process_lp(&mut self, v0: f64) -> f64 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v2
    }

    #[inline]
    fn process_hp(&mut self, v0: f64) -> f64 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        v0 - self.k * v1 - v2
    }
}

/// Stepped High-Pass Filter frequency selector matching the Mammut faceplate (`16..44 Hz`).
#[derive(ParamEnum, Debug, Default)]
pub enum HpfFreq {
    #[name = "16 Hz"]
    Hz16,
    #[name = "21 Hz"]
    Hz21,
    #[default]
    #[name = "26 Hz"]
    Hz26,
    #[name = "31 Hz"]
    Hz31,
    #[name = "34 Hz"]
    Hz34,
    #[name = "44 Hz"]
    Hz44,
}

impl HpfFreq {
    pub const ALL: [Self; 6] = [
        Self::Hz16,
        Self::Hz21,
        Self::Hz26,
        Self::Hz31,
        Self::Hz34,
        Self::Hz44,
    ];

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Hz16 => 0,
            Self::Hz21 => 1,
            Self::Hz26 => 2,
            Self::Hz31 => 3,
            Self::Hz34 => 4,
            Self::Hz44 => 5,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hz16 => "16",
            Self::Hz21 => "21",
            Self::Hz26 => "26",
            Self::Hz31 => "31",
            Self::Hz34 => "34",
            Self::Hz44 => "44",
        }
    }

    /// Analog 12 dB/oct parameters `(fc_hz, q, gain)` for `(left, right)`.
    #[inline]
    #[must_use]
    pub const fn params_12db(self, ch: usize) -> (f64, f64, f64) {
        match (self, ch) {
            (Self::Hz16, 0) => (15.565, 0.7062, 0.996_162),
            (Self::Hz16, _) => (15.737, 0.7062, 0.996_186),
            (Self::Hz21, 0) => (20.099, 0.7063, 0.995_111),
            (Self::Hz21, _) => (20.041, 0.7062, 0.995_163),
            (Self::Hz26, 0) => (25.677, 0.7063, 0.993_842),
            (Self::Hz26, _) => (25.656, 0.7063, 0.993_925),
            (Self::Hz31, 0) => (30.966, 0.7063, 0.992_654),
            (Self::Hz31, _) => (30.955, 0.7063, 0.992_759),
            (Self::Hz34, 0) => (33.187, 0.7061, 0.992_168),
            (Self::Hz34, _) => (33.172, 0.7061, 0.992_216),
            (Self::Hz44, 0) => (42.514, 0.7063, 0.990_063),
            (Self::Hz44, _) => (42.598, 0.7063, 0.990_100),
        }
    }

    /// Analog 18 dB/oct parameters `(f1_hz, f2_hz, q2, gain)` for `(left, right)`.
    #[inline]
    #[must_use]
    pub const fn params_18db(self, ch: usize) -> (f64, f64, f64, f64) {
        match (self, ch) {
            (Self::Hz16, 0) => (15.861, 15.981, 1.0138, 0.995_130),
            (Self::Hz16, _) => (15.917, 16.159, 1.0137, 0.995_151),
            (Self::Hz21, 0) => (20.193, 20.636, 1.0141, 0.993_848),
            (Self::Hz21, _) => (20.186, 20.580, 1.0138, 0.993_906),
            (Self::Hz26, 0) => (26.077, 26.361, 1.0137, 0.992_203),
            (Self::Hz26, _) => (25.775, 26.341, 1.0136, 0.992_309),
            (Self::Hz31, 0) => (31.603, 31.788, 1.0133, 0.990_701),
            (Self::Hz31, _) => (31.484, 31.779, 1.0133, 0.990_825),
            (Self::Hz34, 0) => (33.596, 34.071, 1.0126, 0.990_029),
            (Self::Hz34, _) => (33.597, 34.058, 1.0126, 0.990_094),
            (Self::Hz44, 0) => (43.003, 43.641, 1.0124, 0.987_317),
            (Self::Hz44, _) => (43.391, 43.729, 1.0124, 0.987_367),
        }
    }
}

/// High-Pass Filter slope selector (`12 dB/oct` or `18 dB/oct`).
#[derive(ParamEnum, Debug, Default)]
pub enum HpfSlope {
    #[name = "12 dB/oct"]
    Db12,
    #[default]
    #[name = "18 dB/oct"]
    Db18,
}

impl HpfSlope {
    pub const ALL: [Self; 2] = [Self::Db12, Self::Db18];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Db12 => "12 dB",
            Self::Db18 => "18 dB",
        }
    }
}

/// Per-channel pre-crossover input High-Pass Filter.
///
/// Implements the analog pole-zero topology:
/// - `12 dB/oct`: 2nd-order TPT SVF Butterworth (`Q ≈ 0.706`) with analog insertion trim
/// - `18 dB/oct`: 1st-order bilinear HP (`f1`) cascaded with 2nd-order TPT SVF HP (`f2`, `Q2 ≈ 1.013`)
///   with analog insertion trim.
#[derive(Copy, Clone, Debug, Default)]
pub struct MammutHpf {
    hp1: OnePoleHp,
    hp2: SvfBiquad,
    gain: f64,
    last_freq: Option<HpfFreq>,
    last_slope: Option<HpfSlope>,
    sample_rate: f64,
}

impl MammutHpf {
    #[inline]
    pub fn configure(&mut self, freq: HpfFreq, slope: HpfSlope, ch: usize, sample_rate: f64) {
        if self.last_freq == Some(freq)
            && self.last_slope == Some(slope)
            && (self.sample_rate - sample_rate).abs() < 1e-6
        {
            return;
        }
        self.last_freq = Some(freq);
        self.last_slope = Some(slope);
        self.sample_rate = sample_rate;
        match slope {
            HpfSlope::Db12 => {
                let (fc, q, g) = freq.params_12db(ch);
                self.hp2.set_with_q(fc, q, sample_rate);
                self.gain = g;
            }
            HpfSlope::Db18 => {
                let (f1, f2, q2, g) = freq.params_18db(ch);
                self.hp1.set_cutoff(f1, sample_rate);
                self.hp2.set_with_q(f2, q2, sample_rate);
                self.gain = g;
            }
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.hp1.reset();
        self.hp2.reset();
    }

    #[inline]
    #[must_use]
    pub fn process(&mut self, x: f64, slope: HpfSlope) -> f64 {
        let y = match slope {
            HpfSlope::Db12 => self.hp2.process_hp(x),
            HpfSlope::Db18 => self.hp2.process_hp(self.hp1.process(x)),
        };
        y * self.gain
    }
}

/// 4th-order Linkwitz-Riley (`LR4`, 24 dB/oct) per-channel band splitter.
///
/// Both outputs satisfy `|H_lp(jw) + H_hp(jw)| == 1.0` everywhere for a flat-sum
/// 24 dB/oct analog crossover.
#[derive(Copy, Clone, Debug, Default)]
pub struct Lr4Crossover {
    lp1: SvfBiquad,
    lp2: SvfBiquad,
    hp1: SvfBiquad,
    hp2: SvfBiquad,
    fc_lp_hz: f64,
    fc_hp_hz: f64,
    q_lp: f64,
    q_hp: f64,
    sample_rate: f64,
}

impl Lr4Crossover {
    /// Configures the LR4 band splitter with analog LP/HP corner & Q tolerances.
    /// Ideal symmetric LR4 uses `fc_hp_hz == fc_lp_hz` and `q_lp == q_hp == FRAC_1_SQRT_2`.
    #[inline]
    pub fn set_params_analog(
        &mut self,
        fc_lp_hz: f64,
        fc_hp_hz: f64,
        q_lp: f64,
        q_hp: f64,
        sample_rate: f64,
    ) {
        if (self.fc_lp_hz - fc_lp_hz).abs() > 1e-6
            || (self.fc_hp_hz - fc_hp_hz).abs() > 1e-6
            || (self.q_lp - q_lp).abs() > 1e-6
            || (self.q_hp - q_hp).abs() > 1e-6
            || (self.sample_rate - sample_rate).abs() > 1e-6
        {
            self.fc_lp_hz = fc_lp_hz;
            self.fc_hp_hz = fc_hp_hz;
            self.q_lp = q_lp;
            self.q_hp = q_hp;
            self.sample_rate = sample_rate;
            self.lp1.set_with_q(fc_lp_hz, q_lp, sample_rate);
            self.lp2.set_with_q(fc_lp_hz, q_lp, sample_rate);
            self.hp1.set_with_q(fc_hp_hz, q_hp, sample_rate);
            self.hp2.set_with_q(fc_hp_hz, q_hp, sample_rate);
        }
    }

    #[inline]
    pub fn set_params(&mut self, fc_hz: f64, sample_rate: f64) {
        self.set_params_analog(fc_hz, fc_hz, FRAC_1_SQRT_2, FRAC_1_SQRT_2, sample_rate);
    }

    #[inline]
    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp1.reset();
        self.hp2.reset();
    }

    /// Splits input `x` into `(low, high)` where `low + high` is an exact unit-magnitude all-pass.
    #[inline]
    #[must_use]
    pub fn split(&mut self, x: f64) -> (f64, f64) {
        let lp = self.lp2.process_lp(self.lp1.process_lp(x));
        let hp = self.hp2.process_hp(self.hp1.process_hp(x));
        (lp, hp)
    }
}

/// 1st-order bilinear high-pass filter in `f64` (used for baseline AC coupling and rectifier DC blocking).
#[derive(Copy, Clone, Debug, Default)]
pub struct OnePoleHp {
    a: f64,
    g: f64,
    x_prev: f64,
    y_prev: f64,
}

impl OnePoleHp {
    #[inline]
    pub fn set_cutoff(&mut self, fc_hz: f64, sample_rate: f64) {
        let w = (PI * fc_hz.clamp(0.1, 0.45 * sample_rate) / sample_rate).tan();
        let inv = 1.0 / (1.0 + w);
        self.g = inv;
        self.a = (1.0 - w) * inv;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.y_prev = 0.0;
    }

    #[inline]
    #[must_use]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.g * (x - self.x_prev) + self.a * self.y_prev;
        self.x_prev = x;
        self.y_prev = y;
        y
    }
}

