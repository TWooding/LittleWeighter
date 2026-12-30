//! Physical Pre-Crossover HPF, Single-Core Composite Steel/Nickel Transformer & 2nd-Harmonic Engine:
//!   0. Pre-Crossover High-Pass Filter (`16 / 21 / 26 / 31 / 34 / 44 Hz`, `12` or `18 dB/oct`).
//!   1. Input AC Coupling (`1.45 Hz` 1-pole HPF).
//!   2. Stepped Pre-Drive Op-Amp with Shunt-Leg AC Capacitor `C_g` & Pre-Rail Clamp (`±V_rail_pre`):
//!      Models the step-dependent low-frequency pole `f0(step) = f0 + f_slope * G_step` across all
//!      8 drive steps while keeping capacitor charge bounded under heavy overdrive.
//!   3. Single Composite Steel/Nickel Transformer Core ODE (single magnetic flux state `Phi`):
//!      Implicit trapezoidal + Newton-Raphson solver combining Nickel lamination knee (`~0.96 mVs`),
//!      rate-independent Dahl/Rayleigh hysteresis, 5th-order permeability curvature, Steel knee,
//!      and op-amp driver current-limit collapse (`±I_max`).
//!   4. Driver & Output Buffer Voltage-Domain Nonlinearity + Hyperbolic Op-Amp Rail Ceiling (`±0.375 V`).
//!   5. Level-Compensated Post-Pad (`out_trim / G_step`).
//!   6. Post-Transformer 2nd Harmonics (`Off / Low / High`): AC-coupled precision full-wave rectifier
//!      `sqrt(y^2 + eps^2) - eps` (`-54 dBc` Low / `-46 dBc` High).

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU32, Ordering};
use truce::prelude::*;

use crate::crossover::{CrossoverFreq, HpfFreq, HpfSlope, Lr4Crossover, MammutHpf, OnePoleHp};
use crate::oversample::{ChannelOversampler, OversampleMode, PolyphaseTables};

/// Reference calibration level: `0 dBFS = +19.0 dBu`.
pub const HARDWARE_REF_DBU: f64 = 19.0;

// --- Shared Single-Core Composite Steel/Nickel Circuit Constants ---

const INV_G0: f64 = 0.311_581;
const V_RAIL_PRE_ASYM: f64 = 0.004_461;
const HYST_1: f64 = 0.000_219;
const KNEE_2: f64 = 0.013_214e-3;
const I_MAX_ASYM: f64 = -0.065_000;
const R_LOAD: f64 = 7.722_861;
const R_S2: f64 = 0.085_116;
const V_RAIL_POST_ASYM: f64 = 0.000_555;

/// Selectable transformer core model for instant A/B comparison.
#[derive(ParamEnum, Debug, Default)]
pub enum CoreModel {
    #[name = "Model A (Wideband)"]
    ModelA,
    #[default]
    #[name = "Model B (Mid Def)"]
    ModelB,
}

impl CoreModel {
    pub const ALL: [Self; 2] = [Self::ModelA, Self::ModelB];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ModelA => "A",
            Self::ModelB => "B",
        }
    }

    #[inline]
    #[must_use]
    pub const fn core_for_channel(self, ch: usize) -> &'static CoreParams {
        match (self, ch) {
            (Self::ModelA, 0) => &CORE_A_LEFT,
            (Self::ModelA, _) => &CORE_A_RIGHT,
            (Self::ModelB, 0) => &CORE_B_LEFT,
            (Self::ModelB, _) => &CORE_B_RIGHT,
        }
    }
}

/// Per-channel physical transformer core & driver parameters.
#[derive(Copy, Clone, Debug)]
pub struct CoreParams {
    pub f_g_slope_hz: f64,
    pub v_rail_pre: f64,
    pub f0_hz: f64,
    pub phi1: f64,
    pub w1: f64,
    pub knee1: f64,
    pub c5: f64,
    pub g_eddy: f64,
    /// Rate-independent Dahl/Rayleigh magnetic hysteresis gain.
    pub g_bw: f64,
    /// Characteristic flux scale of the minor hysteresis loop (`Vs`).
    pub phi_c: f64,
    pub phi2: f64,
    pub w2: f64,
    pub i_max: f64,
    /// Internal driver voltage-domain cubic/quintic nonlinearity (`+0°` midrange presence).
    pub a_v3: f64,
    pub a_v5: f64,
    /// Full-scale output stage subtle cubic warmth (`+0°` frequency-independent definition).
    pub a_y3: f64,
    pub v_rail_post: f64,
    pub post_rail_eps: f64,
    pub out_trim: f64,
}

/// Model A (Left): Previous wideband stereo + hysteresis model (flux-only sub-rail harmonics).
const CORE_A_LEFT: CoreParams = CoreParams {
    f_g_slope_hz: 1.424_704,
    v_rail_pre: 0.469_938,
    f0_hz: 1.588_917,
    phi1: 0.976_140e-3,
    w1: 36.828_382,
    knee1: 0.035_566e-3,
    c5: 0.000_668,
    g_eddy: 0.004_898,
    g_bw: 1.270_284,
    phi_c: 0.427_689e-3,
    phi2: 1.723_991e-3,
    w2: 382.595_689,
    i_max: 0.261_688,
    a_v3: 0.0,
    a_v5: 0.0,
    a_y3: 0.0,
    v_rail_post: 0.374_910,
    post_rail_eps: 0.001_0,
    out_trim: 1.013_300,
};

/// Model A (Right): Previous wideband stereo tolerance pair.
const CORE_A_RIGHT: CoreParams = CoreParams {
    f_g_slope_hz: 1.395_061,
    v_rail_pre: 0.467_233,
    f0_hz: 1.644_140,
    phi1: 0.953_898e-3,
    w1: 41.138_067,
    knee1: 0.014_866e-3,
    c5: 0.000_878,
    g_eddy: 0.005_607,
    g_bw: 0.729_868,
    phi_c: 0.177_864e-3,
    phi2: 1.650_000e-3,
    w2: 398.082_458,
    i_max: 0.240_778,
    a_v3: 0.0,
    a_v5: 0.0,
    a_y3: 0.0,
    v_rail_post: 0.374_348,
    post_rail_eps: 0.001_0,
    out_trim: 1.011_000,
};

/// Model B (Left): Open-mid stereo core with clean post-pad cubic warmth (zero expanding `v^5`
/// cancellation in the `273–288 Hz` band) and refined L/R crossover stereo width.
const CORE_B_LEFT: CoreParams = CoreParams {
    f_g_slope_hz: 1.424_704,
    v_rail_pre: 0.469_938,
    f0_hz: 1.588_917,
    phi1: 0.976_140e-3,
    w1: 36.828_382,
    knee1: 0.035_566e-3,
    c5: 0.000_668,
    g_eddy: 0.004_898,
    g_bw: 1.270_284,
    phi_c: 0.427_689e-3,
    phi2: 1.723_991e-3,
    w2: 382.595_689,
    i_max: 0.261_688,
    a_v3: 0.0,
    a_v5: 0.0,
    a_y3: 0.002_800,
    v_rail_post: 0.374_910,
    post_rail_eps: 0.000_750,
    out_trim: 1.013_300,
};

/// Model B (Right): Open-mid analog stereo tolerance pair.
const CORE_B_RIGHT: CoreParams = CoreParams {
    f_g_slope_hz: 1.395_061,
    v_rail_pre: 0.467_233,
    f0_hz: 1.644_140,
    phi1: 0.953_898e-3,
    w1: 41.138_067,
    knee1: 0.014_866e-3,
    c5: 0.000_878,
    g_eddy: 0.005_607,
    g_bw: 0.729_868,
    phi_c: 0.177_864e-3,
    phi2: 1.650_000e-3,
    w2: 398.082_458,
    i_max: 0.240_778,
    a_v3: 0.0,
    a_v5: 0.0,
    a_y3: 0.002_750,
    v_rail_post: 0.374_348,
    post_rail_eps: 0.000_680,
    out_trim: 1.011_000,
};

/// 8-position stepped pre-drive gains (dB relative to Step 5 = 0 dB).
pub const STEP_DRIVE_DB: [f64; 8] = [
    -9.577_237, // Step 1 (Min, +14 dBu headroom)
    -7.404_592, // Step 2
    -5.798_968, // Step 3 (+8 dBu blue zone)
    -3.465_648, // Step 4
    0.000_000,  // Step 5 (+4 dBu amber zone)
    2.513_887,  // Step 6
    4.102_076,  // Step 7 (0 dBu red zone)
    7.448_961,  // Step 8 (Max)
];

/// Post-transformer 2nd Harmonics rectifier blend gains (`Low` ≈ -54 dBc, `High` ≈ -46 dBc).
const H2_B_LOW: f64 = 0.005_482;
const H2_B_HIGH: f64 = 0.013_239;
/// Silicon diode turn-on knee smoothing (`-36.5 dBFS`).
const H2_EPS: f64 = 0.015_042;
/// Rectifier AC-coupling DC-blocker cutoff (Hz).
const H2_DC_HZ: f64 = 5.0;
/// Input stage AC-coupling HPF cutoff (Hz).
const BASELINE_AC_HZ: f64 = 1.45;

/// Subtle low-band stereo focus cross-bleed (`-55.2 dB` linear gain).
const LOW_BAND_MONO_BLEED: f64 = 0.001_738;

/// Stepped 8-position Saturation Amount switch (`Min` .. `Max`).
#[derive(ParamEnum, Debug, Default)]
pub enum SaturationStep {
    #[default]
    #[name = "1 (Min)"]
    Step1,
    #[name = "2"]
    Step2,
    #[name = "3"]
    Step3,
    #[name = "4"]
    Step4,
    #[name = "5"]
    Step5,
    #[name = "6"]
    Step6,
    #[name = "7"]
    Step7,
    #[name = "8 (Max)"]
    Step8,
}

impl SaturationStep {
    pub const ALL: [Self; 8] = [
        Self::Step1,
        Self::Step2,
        Self::Step3,
        Self::Step4,
        Self::Step5,
        Self::Step6,
        Self::Step7,
        Self::Step8,
    ];

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Step1 => 0,
            Self::Step2 => 1,
            Self::Step3 => 2,
            Self::Step4 => 3,
            Self::Step5 => 4,
            Self::Step6 => 5,
            Self::Step7 => 6,
            Self::Step8 => 7,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Step1 => "1 · Min",
            Self::Step2 => "2",
            Self::Step3 => "3",
            Self::Step4 => "4",
            Self::Step5 => "5",
            Self::Step6 => "6",
            Self::Step7 => "7",
            Self::Step8 => "8 · Max",
        }
    }

    #[inline]
    #[must_use]
    pub const fn zone_hint(self) -> &'static str {
        match self {
            Self::Step1 | Self::Step2 => "+14 dBu",
            Self::Step3 | Self::Step4 => "+8 dBu",
            Self::Step5 | Self::Step6 => "+4 dBu",
            Self::Step7 | Self::Step8 => "0 dBu",
        }
    }
}

/// Stepped 2nd Harmonics silicon rectifier selector (`Off / Low / High`).
#[derive(ParamEnum, Debug, Default)]
pub enum SecondHarmonicsMode {
    #[default]
    #[name = "Off"]
    Off,
    #[name = "Low"]
    Low,
    #[name = "High"]
    High,
}

impl SecondHarmonicsMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::Low, Self::High];

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Low => "LOW",
            Self::High => "HIGH",
        }
    }

    #[inline]
    #[must_use]
    pub const fn blend_gain(self) -> f64 {
        match self {
            Self::Off => 0.0,
            Self::Low => H2_B_LOW,
            Self::High => H2_B_HIGH,
        }
    }

    /// Analog insertion gain trim of the 2nd Harmonics rectifier stage (`-0.04 dB` Low, `-0.10 dB` High).
    #[inline]
    #[must_use]
    pub const fn insertion_gain(self) -> f64 {
        match self {
            Self::Off => 1.0,
            Self::Low => 0.995_405,  // -0.04 dB
            Self::High => 0.988_553, // -0.10 dB
        }
    }
}

/// Wait-free atomic telemetry shared between the audio thread and the egui UI.
#[derive(Default)]
pub struct UiTelemetry {
    /// Peak low-band flux utilization (`|Phi_1| / Phi_1_sat`, `0.0..=2.5`) as f32 bits.
    flux_peak: AtomicU32,
    /// Peak output rail drive ratio (`|v_pre_rail| / V_rail_post`, `0.0..=2.0`) as f32 bits.
    rail_peak: AtomicU32,
    /// Input peak level (`0.0..=2.0`) as f32 bits.
    in_peak: AtomicU32,
    /// Output peak level (`0.0..=2.0`) as f32 bits.
    out_peak: AtomicU32,
}

impl UiTelemetry {
    #[inline]
    pub fn push_block(&self, flux: f32, rail: f32, in_pk: f32, out_pk: f32) {
        self.flux_peak.store(flux.to_bits(), Ordering::Relaxed);
        self.rail_peak.store(rail.to_bits(), Ordering::Relaxed);
        self.in_peak.store(in_pk.to_bits(), Ordering::Relaxed);
        self.out_peak.store(out_pk.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    #[must_use]
    pub fn read(&self) -> (f32, f32, f32, f32) {
        (
            f32::from_bits(self.flux_peak.load(Ordering::Relaxed)),
            f32::from_bits(self.rail_peak.load(Ordering::Relaxed)),
            f32::from_bits(self.in_peak.load(Ordering::Relaxed)),
            f32::from_bits(self.out_peak.load(Ordering::Relaxed)),
        )
    }
}

/// Per-channel single-core composite Steel/Nickel transformer saturation state
/// + stepped gain shunt-cap op-amp + driver/output voltage nonlinearity + 2nd-harmonic rectifier.
#[derive(Copy, Clone, Debug, Default)]
pub struct TransformerChannel {
    // Precomputed sample-rate coefficients (updated on `reset` or core switch)
    half_dt: f64,
    last_f_g_slope: f64,
    cap_c_c: f64,
    cap_c_o: f64,

    // Stage 1: Stepped gain op-amp shunt-cap state
    v_c: f64,
    v_op_prev: f64,
    // Stage 2: Unified composite Steel/Nickel core flux, hysteresis lag state & secondary voltage
    phi: f64,
    phi_h: f64,
    v_prev: f64,

    // Post-transformer 2nd-harmonic rectifier DC-blocking 1-pole HPF
    h2_dc: OnePoleHp,
    // Baseline analog AC-coupling 1-pole HPF (`1.45 Hz`)
    ac_hp: OnePoleHp,
}

impl TransformerChannel {
    #[inline]
    fn update_cap_coeffs(&mut self, f_g_slope_hz: f64) {
        if (self.last_f_g_slope - f_g_slope_hz).abs() < 1e-9 {
            return;
        }
        self.last_f_g_slope = f_g_slope_hz;
        let w_slope = TAU * f_g_slope_hz;
        let w_z = w_slope * INV_G0;
        let inv_dc = 1.0 / (1.0 + self.half_dt * w_z);
        self.cap_c_c = (1.0 - self.half_dt * w_z) * inv_dc;
        self.cap_c_o = (self.half_dt * w_slope) * inv_dc;
    }

    pub fn reset(&mut self, os_sample_rate: f64) {
        let sr = os_sample_rate.max(8_000.0);
        let half_dt = 0.5 / sr;
        self.half_dt = half_dt;
        self.last_f_g_slope = -1.0;
        self.update_cap_coeffs(CORE_B_LEFT.f_g_slope_hz);

        self.v_c = 0.0;
        self.v_op_prev = 0.0;
        self.phi = 0.0;
        self.phi_h = 0.0;
        self.v_prev = 0.0;

        self.h2_dc.set_cutoff(H2_DC_HZ, sr);
        self.h2_dc.reset();
        self.ac_hp.set_cutoff(BASELINE_AC_HZ, sr);
        self.ac_hp.reset();
    }

    /// Processes a single oversampled low-band sample through the composite Steel/Nickel
    /// transformer ODE + post-rectifier 2nd harmonics. Returns `(y_out, flux_ratio, rail_ratio)`.
    #[inline]
    pub fn process_sample(
        &mut self,
        x_lp: f64,
        g_step: f64,
        h2_mode: SecondHarmonicsMode,
        core: &CoreParams,
    ) -> (f64, f64, f64) {
        self.update_cap_coeffs(core.f_g_slope_hz);
        let half_dt = self.half_dt;

        // 0. Baseline unit AC coupling (keeps sub-1.5 Hz DC out of transformer flux integrator)
        let x_ac = self.ac_hp.process(x_lp);

        // 1. Stepped gain op-amp with shunt-leg AC capacitor C_g + pre-rail clamp
        let vr_pre_pos = core.v_rail_pre * (1.0 + V_RAIL_PRE_ASYM);
        let vr_pre_neg = core.v_rail_pre * (1.0 - V_RAIL_PRE_ASYM);
        let fb_gain = (g_step - INV_G0).max(0.0);
        let base_c = self.cap_c_c * self.v_c + self.cap_c_o * self.v_op_prev;
        let gx = g_step * x_ac;
        let mut v_op = soft_clamp_48(
            (gx - fb_gain * base_c) / (1.0 + fb_gain * self.cap_c_o),
            vr_pre_pos,
            vr_pre_neg,
        );
        let mut v_c = base_c + self.cap_c_o * v_op;
        v_op = soft_clamp_48(gx - fb_gain * v_c, vr_pre_pos, vr_pre_neg);
        v_c = base_c + self.cap_c_o * v_op;
        self.v_c = flush_denormal(v_c);
        self.v_op_prev = flush_denormal(v_op);

        // 2. Single Composite Steel/Nickel Core ODE (implicit trapezoidal + Newton-Raphson)
        let w0 = TAU * core.f0_hz;
        let inv_p1 = 1.0 / core.phi1;
        let r_lin = 1.0 + core.g_eddy;
        let im_pos = core.i_max * (1.0 + I_MAX_ASYM);
        let im_neg = core.i_max * (1.0 - I_MAX_ASYM);
        let use_bw = core.g_bw > 0.0;
        let inv_phi_c = 1.0 / core.phi_c;
        let phi_prev = self.phi;
        let phi_h_prev = self.phi_h;
        let base = phi_prev + half_dt * self.v_prev;
        let mut v = self.v_prev;
        for _ in 0..7 {
            let p = base + half_dt * v;

            // Optional rate-independent Dahl/Rayleigh minor-loop hysteresis lag
            let (i_bw, di_bw_dv) = if use_bw {
                let av = (v * v + 1e-10).sqrt();
                let a_bw = half_dt * av * inv_phi_c;
                let inv_1abw = 1.0 / (1.0 + a_bw);
                let ph_new = (phi_h_prev * (1.0 - a_bw) + a_bw * (phi_prev + p)) * inv_1abw;
                (core.g_bw * (p - ph_new), core.g_bw * half_dt * inv_1abw)
            } else {
                (0.0, 0.0)
            };

            let (exc1, dexc1) = softplus_odd_and_deriv(p, core.phi1, core.knee1);
            let (exc2, dexc2) = softplus_odd_and_deriv(p, core.phi2, KNEE_2);
            let u = p * inv_p1;
            let u2 = u * u;
            let u4 = u2 * u2;
            let i_m1 = w0 * p + core.c5 * (u4 * u) + core.w1 * exc1 + i_bw;
            let di_m1_dp = w0 + 5.0 * core.c5 * u4 * inv_p1 + core.w1 * dexc1;
            let i_m2 = core.w2 * exc2;
            let di_m2_dp = core.w2 * dexc2;
            let r_dyn = r_lin + HYST_1 * dexc1;

            let v_v = (v_op - i_m1 - R_S2 * i_m2) / r_dyn;
            let i_tot = i_m1 + i_m2;
            let di_tot_dv = half_dt * (di_m1_dp + di_m2_dp) + di_bw_dv;
            let v_hi = R_LOAD * (im_pos - i_tot);
            let v_lo = R_LOAD * (-im_neg - i_tot);

            let (f, df) = if v_v > v_hi {
                (v - v_hi, 1.0 + R_LOAD * di_tot_dv)
            } else if v_v < v_lo {
                (v - v_lo, 1.0 + R_LOAD * di_tot_dv)
            } else {
                (
                    r_dyn * v + i_m1 + R_S2 * i_m2 - v_op,
                    r_dyn + half_dt * (di_m1_dp + R_S2 * di_m2_dp) + di_bw_dv,
                )
            };
            let step = f / df;
            v -= step;
            if step.abs() < 1e-11 {
                break;
            }
        }
        let phi_new = base + half_dt * v;
        let phi_h_new = if use_bw {
            let av = (v * v + 1e-10).sqrt();
            let a_bw = half_dt * av * inv_phi_c;
            (phi_h_prev * (1.0 - a_bw) + a_bw * (phi_prev + phi_new)) / (1.0 + a_bw)
        } else {
            phi_new
        };
        self.phi = flush_denormal(phi_new);
        self.phi_h = flush_denormal(phi_h_new);
        self.v_prev = flush_denormal(v);

        // 3. Internal driver voltage-domain odd nonlinearity (frequency-independent midrange definition)
        let vc = v.clamp(-0.5, 0.5);
        let vc2 = vc * vc;
        let v_stage = v - (core.a_v3 * vc2 - core.a_v5 * vc2 * vc2) * vc;

        // 4. Post-transformer output op-amp rail clamp (±0.375 V, dead-flat peaks)
        let vr_post_pos = core.v_rail_post * (1.0 + V_RAIL_POST_ASYM);
        let vr_post_neg = core.v_rail_post * (1.0 - V_RAIL_POST_ASYM);
        let rail_ratio = v_stage.abs() / core.v_rail_post;
        let v_post = hyp_clamp_asym(v_stage, vr_post_pos, vr_post_neg, core.post_rail_eps);

        // 5. Level-compensated post-pad + subtle output-stage cubic warmth (strictly monotonic)
        let y_raw = (core.out_trim / g_step) * v_post;
        let y_xfmr = if core.a_y3 > 0.0 {
            let yl = y_raw / (1.0 + y_raw * y_raw).sqrt();
            y_raw - core.a_y3 * (yl * yl) * yl
        } else {
            y_raw
        };

        // 6. Post-transformer 2nd Harmonics precision rectifier (always tick DC blocker)
        let rect = (y_xfmr * y_xfmr + H2_EPS * H2_EPS).sqrt() - H2_EPS;
        let rect_ac = self.h2_dc.process(rect);
        let h2_blend = h2_mode.blend_gain();
        let y_out = if h2_blend > 0.0 {
            (y_xfmr + h2_blend * rect_ac) * h2_mode.insertion_gain()
        } else {
            y_xfmr
        };

        (y_out, (self.phi / core.phi1).abs(), rail_ratio)
    }
}

/// Hybrid Automatic Gain Compensation tracker:
/// - Instant feedforward cancellation of `IN TRIM` (`1 / in_gain`)
/// - Slow (`400 ms`), noise-gated (`> -50 dBFS`) stereo RMS ratio follower correcting residual
///   loudness shifts from rail clipping, core collapse, HPF, or 2nd harmonics without pumping.
#[derive(Copy, Clone, Debug)]
struct AutoGainTracker {
    alpha_rms: f64,
    alpha_gate: f64,
    alpha_gain: f64,
    alpha_toggle: f64,
    p_in: f64,
    p_wet: f64,
    gate_env: f64,
    res_gain: f64,
    ff_blend: f64,
    rms_blend: f64,
}

impl Default for AutoGainTracker {
    fn default() -> Self {
        let mut t = Self {
            alpha_rms: 0.0,
            alpha_gate: 0.0,
            alpha_gain: 0.0,
            alpha_toggle: 0.0,
            p_in: 0.0,
            p_wet: 0.0,
            gate_env: 0.0,
            res_gain: 1.0,
            ff_blend: 0.0,
            rms_blend: 0.0,
        };
        t.reset(48_000.0);
        t
    }
}

impl AutoGainTracker {
    fn reset(&mut self, sample_rate: f64) {
        let sr = sample_rate.max(8_000.0);
        self.alpha_rms = 1.0 - (-1.0 / (0.400 * sr)).exp();
        self.alpha_gate = 1.0 - (-1.0 / (0.040 * sr)).exp();
        self.alpha_gain = 1.0 - (-1.0 / (0.250 * sr)).exp();
        self.alpha_toggle = 1.0 - (-1.0 / (0.025 * sr)).exp();
        self.p_in = 0.0;
        self.p_wet = 0.0;
        self.gate_env = 0.0;
        self.res_gain = 1.0;
        self.ff_blend = 0.0;
        self.rms_blend = 0.0;
    }

    /// Updates RMS trackers and returns `(ff_gain, total_wet_gain)` to apply to dry/wet paths.
    ///
    /// When `enabled` is true and `listen` is active, the `-IN TRIM` feedforward cancellation stays
    /// engaged so soloing the low band never jumps by `IN TRIM`, while the RMS residual follower
    /// pauses/bypasses so it does not boost the band-limited low band up to fullband RMS.
    #[inline]
    fn process(
        &mut self,
        raw: (f64, f64),
        wet: (f64, f64),
        in_gain: f64,
        enabled: bool,
        listen: bool,
    ) -> (f64, f64) {
        let ff_gain = 1.0 / in_gain.max(1e-4);
        let p_in_inst = 0.5 * (raw.0 * raw.0 + raw.1 * raw.1);
        let wf_l = wet.0 * ff_gain;
        let wf_r = wet.1 * ff_gain;
        let p_wet_inst = 0.5 * (wf_l * wf_l + wf_r * wf_r);

        // Fast gate envelope (`-50 dBFS` = `1e-5` power) prevents pumping during silence/tails
        self.gate_env = flush_denormal(self.gate_env + self.alpha_gate * (p_in_inst - self.gate_env));

        let engage_rms = enabled && !listen;
        if engage_rms && self.gate_env > 1e-5 {
            if self.p_in < 1e-8 && self.p_wet < 1e-8 {
                self.p_in = p_in_inst;
                self.p_wet = p_wet_inst.max(1e-12);
            } else {
                self.p_in = flush_denormal(self.p_in + self.alpha_rms * (p_in_inst - self.p_in));
                self.p_wet = flush_denormal(self.p_wet + self.alpha_rms * (p_wet_inst - self.p_wet));
            }
            if self.p_wet > 1e-9 {
                // Clamp residual trim to ±12 dB (on top of exact feedforward -IN TRIM)
                let target_res = (self.p_in / self.p_wet).sqrt().clamp(0.25, 4.0);
                self.res_gain += self.alpha_gain * (target_res - self.res_gain);
            }
        } else if !enabled {
            // Relax residual gain back to 1.0 while turned off so re-enabling starts cleanly
            self.res_gain += self.alpha_toggle * (1.0 - self.res_gain);
        }

        let target_ff = if enabled { 1.0 } else { 0.0 };
        let target_rms = if engage_rms { 1.0 } else { 0.0 };
        self.ff_blend += self.alpha_toggle * (target_ff - self.ff_blend);
        self.rms_blend += self.alpha_toggle * (target_rms - self.rms_blend);

        let applied_ff = 1.0 + self.ff_blend * (ff_gain - 1.0);
        let applied_res = 1.0 + self.rms_blend * (self.res_gain - 1.0);
        let applied_wet = applied_ff * applied_res;
        (applied_ff, applied_wet)
    }
}

/// Complete zero-allocation stereo DSP engine for Little Weighter.
pub struct WeighterDsp {
    pub sample_rate: f64,
    pub last_oversample: OversampleMode,
    hpf: [MammutHpf; 2],
    xover: [Lr4Crossover; 2],
    xfmr: [TransformerChannel; 2],
    oversampler: [ChannelOversampler; 2],
    tables: PolyphaseTables,
    agc: AutoGainTracker,
}

impl Default for WeighterDsp {
    fn default() -> Self {
        let mut dsp = Self {
            sample_rate: 48_000.0,
            last_oversample: OversampleMode::X4,
            hpf: [MammutHpf::default(); 2],
            xover: [Lr4Crossover::default(); 2],
            xfmr: [TransformerChannel::default(); 2],
            oversampler: [ChannelOversampler::default(); 2],
            tables: PolyphaseTables::new(),
            agc: AutoGainTracker::default(),
        };
        dsp.reset_for_rate(48_000.0, OversampleMode::X4);
        dsp
    }
}

impl WeighterDsp {
    pub fn reset_for_rate(&mut self, sample_rate: f64, oversample: OversampleMode) {
        self.sample_rate = sample_rate.max(8_000.0);
        self.last_oversample = oversample;
        let os_sr = self.sample_rate * (oversample.factor() as f64);
        for ch in 0..2 {
            self.hpf[ch].reset();
            self.xover[ch].reset();
            self.xfmr[ch].reset(os_sr);
            self.oversampler[ch].reset();
        }
        self.agc.reset(self.sample_rate);
    }

    /// Processes a single stereo frame `(in_l, in_r)` and returns `(out_l, out_r, flux_pk, rail_pk)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn process_frame(
        &mut self,
        in_l: f32,
        in_r: f32,
        hpf_on: bool,
        hpf_freq: HpfFreq,
        hpf_slope: HpfSlope,
        sat_on: bool,
        core_model: CoreModel,
        step: SaturationStep,
        h2_mode: SecondHarmonicsMode,
        xover_freq: CrossoverFreq,
        listen: bool,
        input_trim_db: f32,
        output_trim_db: f32,
        mix: f32,
        auto_gain: bool,
        oversample: OversampleMode,
    ) -> (f32, f32, f32, f32) {
        if oversample != self.last_oversample {
            self.reset_for_rate(self.sample_rate, oversample);
        }

        // 0. Pre-crossover High-Pass Filter
        self.hpf[0].configure(hpf_freq, hpf_slope, 0, self.sample_rate);
        self.hpf[1].configure(hpf_freq, hpf_slope, 1, self.sample_rate);

        // 1. Analog LR4 crossover with per-model LP/HP corner & Q tolerances.
        //    Core B uses the exact +0.86% hardware L/R corner spread and matched LP/HP phase
        //    tolerances so the 273–288 Hz upper-bass / lower-mid region stays open and stereo-wide.
        let (lp_trim_l, lp_trim_r) = match core_model {
            CoreModel::ModelA => {
                let (fc_l, fc_r) = xover_freq.calibrated_hz_lr();
                self.xover[0].set_params_analog(
                    fc_l,
                    fc_l * 0.997_83,
                    0.710_81,
                    0.702_19,
                    self.sample_rate,
                );
                self.xover[1].set_params_analog(
                    fc_r,
                    fc_r * 0.999_19,
                    0.706_37,
                    0.706_77,
                    self.sample_rate,
                );
                (0.996_31, 0.996_40)
            }
            CoreModel::ModelB => {
                let (fc_l, fc_r) = xover_freq.calibrated_hz_lr_core_b();
                self.xover[0].set_params_analog(
                    fc_l,
                    fc_l * 1.003_23,
                    0.709_70,
                    0.704_11,
                    self.sample_rate,
                );
                self.xover[1].set_params_analog(
                    fc_r,
                    fc_r * 1.002_64,
                    0.706_69,
                    0.708_31,
                    self.sample_rate,
                );
                (0.997_50, 0.996_67)
            }
        };

        let in_gain = db_to_lin(f64::from(input_trim_db));
        let out_gain = db_to_lin(f64::from(output_trim_db));
        let raw_l = f64::from(in_l);
        let raw_r = f64::from(in_r);
        let xl_in = raw_l * in_gain;
        let xr_in = raw_r * in_gain;

        // Tick HPF & crossover continuously so toggling HPF/Sat never creates state clicks
        let xl_hp = self.hpf[0].process(xl_in, hpf_slope);
        let xr_hp = self.hpf[1].process(xr_in, hpf_slope);
        let xl = if hpf_on { xl_hp } else { xl_in };
        let xr = if hpf_on { xr_hp } else { xr_in };

        let (lp_l_raw, hp_l) = self.xover[0].split(xl);
        let (lp_r_raw, hp_r) = self.xover[1].split(xr);

        // Subtle `-55.2 dB` low-band stereo focus bleed + analog low-band insertion trim
        let lp_l = (lp_l_raw + LOW_BAND_MONO_BLEED * lp_r_raw) * lp_trim_l;
        let lp_r = (lp_r_raw + LOW_BAND_MONO_BLEED * lp_l_raw) * lp_trim_r;

        let g_step = db_to_lin(STEP_DRIVE_DB[step.index()]);
        let core_l = core_model.core_for_channel(0);
        let core_r = core_model.core_for_channel(1);

        let (
            sat_l,
            sat_r,
            dry_lp_l,
            dry_lp_r,
            high_l,
            high_r,
            al_raw_l,
            al_raw_r,
            al_in_gain,
            flux_pk,
            rail_pk,
        ) = match oversample {
            OversampleMode::Off => {
                let (yl, fl, rl) = if sat_on {
                    self.xfmr[0].process_sample(lp_l, g_step, h2_mode, core_l)
                } else {
                    (lp_l, 0.0, 0.0)
                };
                let (yr, fr, rr) = if sat_on {
                    self.xfmr[1].process_sample(lp_r, g_step, h2_mode, core_r)
                } else {
                    (lp_r, 0.0, 0.0)
                };
                (yl, yr, lp_l, lp_r, hp_l, hp_r, raw_l, raw_r, in_gain, fl.max(fr), rl.max(rr))
            }
            OversampleMode::X2 => {
                let (dl, hl, rl_raw, g_al) =
                    self.oversampler[0].delay_quad(lp_l, hp_l, raw_l, in_gain);
                let (dr, hr, rr_raw, _) =
                    self.oversampler[1].delay_quad(lp_r, hp_r, raw_r, in_gain);
                let (yl, fl, rl) = Self::process_channel_os::<2>(
                    &mut self.oversampler[0],
                    &mut self.xfmr[0],
                    lp_l,
                    sat_on,
                    g_step,
                    h2_mode,
                    core_l,
                    &self.tables.x2,
                );
                let (yr, fr, rr) = Self::process_channel_os::<2>(
                    &mut self.oversampler[1],
                    &mut self.xfmr[1],
                    lp_r,
                    sat_on,
                    g_step,
                    h2_mode,
                    core_r,
                    &self.tables.x2,
                );
                (yl, yr, dl, dr, hl, hr, rl_raw, rr_raw, g_al, fl.max(fr), rl.max(rr))
            }
            OversampleMode::X4 => {
                let (dl, hl, rl_raw, g_al) =
                    self.oversampler[0].delay_quad(lp_l, hp_l, raw_l, in_gain);
                let (dr, hr, rr_raw, _) =
                    self.oversampler[1].delay_quad(lp_r, hp_r, raw_r, in_gain);
                let (yl, fl, rl) = Self::process_channel_os::<4>(
                    &mut self.oversampler[0],
                    &mut self.xfmr[0],
                    lp_l,
                    sat_on,
                    g_step,
                    h2_mode,
                    core_l,
                    &self.tables.x4,
                );
                let (yr, fr, rr) = Self::process_channel_os::<4>(
                    &mut self.oversampler[1],
                    &mut self.xfmr[1],
                    lp_r,
                    sat_on,
                    g_step,
                    h2_mode,
                    core_r,
                    &self.tables.x4,
                );
                (yl, yr, dl, dr, hl, hr, rl_raw, rr_raw, g_al, fl.max(fr), rl.max(rr))
            }
        };

        // Bypass the LR4 crossover completely when both HPF & Saturation are off (and not in Listen),
        // eliminating all-pass peak-meter growth while preserving exact oversampler latency alignment.
        let full_bypass = !hpf_on && !sat_on && !listen;
        let (wet_l, wet_r) = if full_bypass {
            (al_raw_l * al_in_gain, al_raw_r * al_in_gain)
        } else if listen {
            (sat_l, sat_r)
        } else {
            (sat_l + high_l, sat_r + high_r)
        };

        // Hybrid Automatic Gain Compensation (latency-aligned -IN TRIM feedforward + slow gated RMS trim)
        let (agc_dry_g, agc_wet_g) = self.agc.process(
            (al_raw_l, al_raw_r),
            (wet_l, wet_r),
            al_in_gain,
            auto_gain,
            listen,
        );

        // Phase-aligned dry/wet Mix + user OUT TRIM
        let m = f64::from(mix.clamp(0.0, 1.0));
        let (out_l, out_r) = if (m - 1.0).abs() < 1e-6 || listen {
            (wet_l * agc_wet_g * out_gain, wet_r * agc_wet_g * out_gain)
        } else {
            let (dry_l, dry_r) = if full_bypass {
                (al_raw_l * al_in_gain, al_raw_r * al_in_gain)
            } else {
                (dry_lp_l + high_l, dry_lp_r + high_r)
            };
            (
                (dry_l * agc_dry_g * (1.0 - m) + wet_l * agc_wet_g * m) * out_gain,
                (dry_r * agc_dry_g * (1.0 - m) + wet_r * agc_wet_g * m) * out_gain,
            )
        };

        (out_l as f32, out_r as f32, flux_pk as f32, rail_pk as f32)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn process_channel_os<const R: usize>(
        oversampler: &mut ChannelOversampler,
        xfmr: &mut TransformerChannel,
        lp_in: f64,
        sat_on: bool,
        g_step: f64,
        h2_mode: SecondHarmonicsMode,
        core: &CoreParams,
        branches: &[[f64; 8]; R],
    ) -> (f64, f64, f64) {
        let mut sub = [0.0_f64; R];
        oversampler.upsample(lp_in, branches, &mut sub);
        let mut fl_max = 0.0_f64;
        let mut rl_max = 0.0_f64;
        if sat_on {
            for s in &mut sub {
                let (y, fl, rl) = xfmr.process_sample(*s, g_step, h2_mode, core);
                *s = y;
                if fl > fl_max {
                    fl_max = fl;
                }
                if rl > rl_max {
                    rl_max = rl;
                }
            }
        }
        let y = oversampler.downsample(&sub, branches);
        (y, fl_max, rl_max)
    }
}

#[inline]
fn flush_denormal(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

/// Fast rational asymmetric rail clamp `x / (1 + |x/lim|^48)^(1/48)` (zero `powf` outside knee).
#[inline]
fn soft_clamp_48(x: f64, lim_p: f64, lim_n: f64) -> f64 {
    let (lim, sign) = if x >= 0.0 { (lim_p, 1.0) } else { (lim_n, -1.0) };
    let r = x.abs() / lim;
    if r <= 0.65 {
        return x;
    }
    if r >= 1.55 {
        return sign * lim;
    }
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let r16 = r8 * r8;
    let r48 = r16 * r16 * r16;
    x / (1.0 + r48).powf(1.0 / 48.0)
}

/// Smooth `C^inf` asymmetric hyperbolic op-amp rail clamp: linear below the rail with a crisp
/// `eps`-wide transition into dead-flat `[-lim_n, +lim_p]` clamping (zero `powf` calls).
#[inline]
fn hyp_clamp_asym(x: f64, lim_p: f64, lim_n: f64, eps: f64) -> f64 {
    let e2 = eps * eps;
    let a = x + lim_n;
    let b = x - lim_p;
    0.5 * ((a * a + e2).sqrt() - (b * b + e2).sqrt() + (lim_p - lim_n))
}

/// Overflow-safe odd softplus `k * (ln(1 + exp((p - ps)/k)) - ln(1 + exp((-p - ps)/k)))`
/// and its derivative `sigmoid((p - ps)/k) + sigmoid((-p - ps)/k)`.
#[inline]
fn softplus_odd_and_deriv(p: f64, ps: f64, k: f64) -> (f64, f64) {
    let inv_k = 1.0 / k;
    let z1 = (p - ps) * inv_k;
    let z2 = (-p - ps) * inv_k;

    let (sp1, sig1) = if z1 > 30.0 {
        (z1, 1.0)
    } else if z1 < -30.0 {
        (0.0, 0.0)
    } else {
        let e1 = z1.exp();
        (e1.ln_1p(), e1 / (1.0 + e1))
    };

    let (sp2, sig2) = if z2 > 30.0 {
        (z2, 1.0)
    } else if z2 < -30.0 {
        (0.0, 0.0)
    } else {
        let e2 = z2.exp();
        (e2.ln_1p(), e2 / (1.0 + e2))
    };

    (k * (sp1 - sp2), sig1 + sig2)
}

#[inline]
#[must_use]
pub fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}
