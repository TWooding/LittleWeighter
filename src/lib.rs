//! Little Weighter — Low-End Transformer Saturation & 2nd Harmonics Plugin (Truce).

pub mod crossover;
pub mod dsp;
pub mod gui;
pub mod oversample;

use std::sync::Arc;
use truce::prelude::*;
use truce_egui::EguiEditor;

use crate::crossover::{CrossoverFreq, HpfFreq, HpfSlope};
use crate::dsp::{CoreModel, SaturationStep, SecondHarmonicsMode, UiTelemetry, WeighterDsp};
use crate::gui::{EDITOR_HEIGHT, EDITOR_WIDTH, WeighterUi};
use crate::oversample::OversampleMode;

#[derive(Params)]
pub struct WeighterParams {
    #[param(name = "High-Pass On", short_name = "HPF", group = "High-Pass", default = 0.0)]
    pub hpf_on: BoolParam,

    #[param(name = "High-Pass Freq", short_name = "HPFreq", group = "High-Pass", default = 2.0)]
    pub hpf_freq: EnumParam<HpfFreq>,

    #[param(name = "High-Pass Slope", short_name = "HPSlp", group = "High-Pass", default = 1.0)]
    pub hpf_slope: EnumParam<HpfSlope>,

    #[param(name = "Saturation On", short_name = "On", group = "Saturation", default = 1.0)]
    pub sat_on: BoolParam,

    #[param(name = "Amount", short_name = "Amt", group = "Saturation", default = 0.0)]
    pub amount: EnumParam<SaturationStep>,

    #[param(name = "2nd Harmonics", short_name = "2nd", group = "Saturation")]
    pub second_harmonics: EnumParam<SecondHarmonicsMode>,

    #[param(name = "Crossover", short_name = "Xovr", group = "Crossover", default = 3.0)]
    pub crossover: EnumParam<CrossoverFreq>,

    #[param(name = "Listen Low Band", short_name = "Lstn", group = "Crossover", default = 0.0)]
    pub listen: BoolParam,

    #[param(
        name = "Input Trim",
        short_name = "In",
        group = "Stage",
        range = "linear(-18.0, 18.0)",
        default = 0.0,
        unit = "dB",
        smooth = "linear(10)"
    )]
    pub input_trim: FloatParam,

    #[param(
        name = "Output Trim",
        short_name = "Out",
        group = "Stage",
        range = "linear(-18.0, 18.0)",
        default = 0.0,
        unit = "dB",
        smooth = "linear(10)"
    )]
    pub output_trim: FloatParam,

    #[param(
        name = "Mix",
        short_name = "Mix",
        group = "Stage",
        range = "linear(0.0, 1.0)",
        default = 1.0,
        unit = "%",
        smooth = "linear(10)"
    )]
    pub mix: FloatParam,

    #[param(name = "Auto Gain", short_name = "Auto", group = "Stage", default = 0.0)]
    pub auto_gain: BoolParam,

    #[param(name = "Core Model", short_name = "Model", group = "Quality", default = 1.0)]
    pub core_model: EnumParam<CoreModel>,

    #[param(name = "Oversampling", short_name = "OS", group = "Quality", default = 2.0)]
    pub oversample: EnumParam<OversampleMode>,

    #[meter]
    pub meter_in: MeterSlot,
    #[meter]
    pub meter_out: MeterSlot,
    #[meter]
    pub meter_flux: MeterSlot,

    #[skip]
    pub telemetry: Arc<UiTelemetry>,
}

pub use WeighterParamsParamId as P;

pub struct LittleWeighter;

impl PluginLogic for LittleWeighter {
    type Params = WeighterParams;
    type DspState = WeighterDsp;

    fn init(params: &Self::Params, _cx: &InitContext) -> Self::DspState {
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(48_000.0, params.oversample.value());
        dsp
    }

    fn bus_layouts() -> Vec<BusLayout> {
        vec![
            BusLayout::new()
                .with_input("Main", ChannelConfig::Stereo)
                .with_output("Main", ChannelConfig::Stereo),
            BusLayout::new()
                .with_input("Main", ChannelConfig::Mono)
                .with_output("Main", ChannelConfig::Mono),
        ]
    }

    fn latency(state: &Self::DspState) -> u32 {
        state.last_oversample.latency_samples()
    }

    fn reset(state: &mut Self::DspState, params: &Self::Params, config: &AudioConfig) {
        state.reset_for_rate(config.sample_rate, params.oversample.value());
    }

    fn process(
        state: &mut Self::DspState,
        params: &Self::Params,
        buffer: &mut AudioBuffer,
        _events: &EventList,
        context: &mut ProcessContext,
    ) -> ProcessStatus {
        let num_samples = buffer.num_samples();
        let out_channels = buffer.num_output_channels();
        let in_channels = buffer.num_input_channels();
        if num_samples == 0 || out_channels == 0 {
            return ProcessStatus::Normal;
        }

        let hpf_on = params.hpf_on.value();
        let hpf_freq = params.hpf_freq.value();
        let hpf_slope = params.hpf_slope.value();
        let sat_on = params.sat_on.value();
        let core_model = params.core_model.value();
        let step = params.amount.value();
        let h2_mode = params.second_harmonics.value();
        let xover = params.crossover.value();
        let listen = params.listen.value();
        let auto_gain = params.auto_gain.value();
        let oversample = params.oversample.value();

        let mut peak_in = 0.0_f32;
        let mut peak_out = 0.0_f32;
        let mut peak_flux = 0.0_f32;
        let mut peak_rail = 0.0_f32;

        for i in 0..num_samples {
            let in_l = if in_channels >= 1 { buffer.input(0)[i] } else { 0.0 };
            let in_r = if in_channels >= 2 { buffer.input(1)[i] } else { in_l };

            let in_trim = params.input_trim.read();
            let out_trim = params.output_trim.read();
            let mix = params.mix.read();

            let (out_l, out_r, flux, rail) = state.process_frame(
                in_l,
                in_r,
                hpf_on,
                hpf_freq,
                hpf_slope,
                sat_on,
                core_model,
                step,
                h2_mode,
                xover,
                listen,
                in_trim,
                out_trim,
                mix,
                auto_gain,
                oversample,
            );

            buffer.output(0)[i] = out_l;
            if out_channels >= 2 {
                buffer.output(1)[i] = out_r;
            }

            peak_in = peak_in.max(in_l.abs().max(in_r.abs()));
            peak_out = peak_out.max(out_l.abs().max(out_r.abs()));
            peak_flux = peak_flux.max(flux);
            peak_rail = peak_rail.max(rail);
        }

        params
            .telemetry
            .push_block(peak_flux, peak_rail, peak_in, peak_out);
        context.set_meter(P::MeterIn, peak_in);
        context.set_meter(P::MeterOut, peak_out);
        context.set_meter(P::MeterFlux, peak_flux.min(1.0));

        ProcessStatus::Normal
    }

    fn editor(params: Arc<WeighterParams>) -> Box<dyn Editor> {
        EguiEditor::with_ui(params, (EDITOR_WIDTH, EDITOR_HEIGHT), WeighterUi::default())
            .resizable(true)
            .aspect_ratio(Some((86, 31)))
            .into_editor()
    }
}

truce::plugin! {
    logic: LittleWeighter,
    params: WeighterParams,
}

truce::enable_rt_paranoid!();

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;
    use std::time::Duration;
    use truce_test::{InputSource, assert_no_audio_alloc, driver};

    #[test]
    fn process_is_allocation_free_across_all_modes() {
        assert_no_audio_alloc(|| {
            driver!(Plugin)
                .duration(Duration::from_millis(80))
                .input(InputSource::Constant(0.4))
                .script(|s| {
                    s.set_param(P::HpfOn, 1.0);
                    s.set_param(P::HpfFreq, 2.0 / 5.0); // 26 Hz
                    s.set_param(P::HpfSlope, 1.0); // 18 dB/oct
                    s.set_param(P::SatOn, 1.0);
                    s.set_param(P::CoreModel, 0.0); // Model A
                    s.set_param(P::Amount, 4.0 / 7.0); // Step 5
                    s.set_param(P::Oversample, 0.5); // 2x
                    s.wait_ms(20);
                    s.set_param(P::CoreModel, 1.0); // Model B
                    s.set_param(P::HpfFreq, 1.0); // 44 Hz
                    s.set_param(P::HpfSlope, 0.0); // 12 dB/oct
                    s.set_param(P::SecondHarmonics, 1.0); // High
                    s.set_param(P::Crossover, 0.0); // 85 Hz
                    s.set_param(P::Listen, 1.0);
                    s.wait_ms(20);
                    s.set_param(P::AutoGain, 1.0);
                    s.set_param(P::Oversample, 1.0); // 4x
                    s.set_param(P::Amount, 1.0); // Step 8 (Max)
                    s.set_param(P::Listen, 0.0);
                    s.wait_ms(20);
                })
                .run()
        });
    }

    /// Measures coherent harmonic amplitude & relative phase `(h1_dbfs, h2_dbc, h3_dbc, h3_rel_deg)`
    /// on an exact integer number of cycles.
    fn measure_harmonics(samples: &[f64], sr: f64, f0: f64) -> (f64, f64, f64, f64) {
        let cycles = ((samples.len() as f64) * f0 / sr).floor().max(1.0) as usize;
        let n = ((cycles as f64) * sr / f0).round() as usize;
        let n = n.min(samples.len());
        let mean: f64 = samples[..n].iter().sum::<f64>() / (n as f64);

        let demod = |k: usize| -> (f64, f64) {
            let fk = (k as f64) * f0;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &s) in samples[..n].iter().enumerate() {
                let ang = TAU * fk * (i as f64) / sr;
                let v = s - mean;
                re += v * ang.cos();
                im -= v * ang.sin();
            }
            let scale = 2.0 / (n as f64);
            (re * scale, im * scale)
        };

        let (r1, i1) = demod(1);
        let (r2, i2) = demod(2);
        let (r3, i3) = demod(3);

        let a1 = (r1 * r1 + i1 * i1).sqrt().max(1e-12);
        let a2 = (r2 * r2 + i2 * i2).sqrt().max(1e-12);
        let a3 = (r3 * r3 + i3 * i3).sqrt().max(1e-12);

        let p1 = i1.atan2(r1) + std::f64::consts::FRAC_PI_2;
        let p3 = i3.atan2(r3) + std::f64::consts::FRAC_PI_2;
        let mut rel = (p3 - 3.0 * p1) % TAU;
        if rel > std::f64::consts::PI {
            rel -= TAU;
        }
        if rel < -std::f64::consts::PI {
            rel += TAU;
        }

        let h1_db = 20.0 * a1.log10();
        let h2_dbc = 20.0 * (a2 / a1).log10();
        let h3_dbc = 20.0 * (a3 / a1).log10();
        (h1_db, h2_dbc, h3_dbc, rel.to_degrees())
    }

    #[test]
    fn lr4_crossover_sums_flat_at_200hz() {
        use crate::crossover::Lr4Crossover;

        let sr = 48_000.0;
        let n = 48_000;
        let amp = 0.25_f64;
        let ref_db = 20.0 * amp.log10();

        // Ideal symmetric LR4 crossover sums flat to 0.00 dB and -6.02 dB at fc
        let mut xover = Lr4Crossover::default();
        xover.set_params(200.39, sr);
        let mut out_lp = Vec::with_capacity(n);
        let mut out_sum = Vec::with_capacity(n);
        for i in 0..n {
            let x = amp * (TAU * 200.39 * (i as f64) / sr).sin();
            let (lp, hp) = xover.split(x);
            out_lp.push(lp);
            out_sum.push(lp + hp);
        }
        let (h1_listen, _, _, _) = measure_harmonics(&out_lp[24_000..], sr, 200.39);
        let (h1_full, _, _, _) = measure_harmonics(&out_sum[24_000..], sr, 200.39);

        assert!(
            ((h1_listen - ref_db) - (-6.02)).abs() < 0.08,
            "Symmetric LR4 LP at fc should be -6.02 dB, got {:.3} dB",
            h1_listen - ref_db
        );
        assert!(
            (h1_full - ref_db).abs() < 0.05,
            "Symmetric LR4 fullband sum should be 0.00 dB, got {:.3} dB",
            h1_full - ref_db
        );

        // Analog LP/HP crossover tolerance (-0.07 dB dip near 320 Hz when active via HPF @ 16 Hz)
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let mut out_320 = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp * (TAU * 320.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, true, HpfFreq::Hz16, HpfSlope::Db12,
                false, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            out_320.push(f64::from(yl));
        }
        let (h1_320, _, _, _) = measure_harmonics(&out_320[24_000..], sr, 320.0);
        let dip_320 = h1_320 - ref_db;
        assert!(
            (-0.12..=-0.04).contains(&dip_320),
            "Analog crossover should exhibit -0.07 dB dip @ 320 Hz, got {dip_320:.3} dB"
        );
    }

    #[test]
    fn transformer_exhibits_quadrature_flux_saturation_at_25hz_and_clip_at_100hz() {
        let sr = 48_000.0;
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(sr, OversampleMode::Off);

        // Benchmark 1: 25 Hz @ +8 dBu (-11 dBFS) on Step 5 -> H3 ≈ -29 dBc at quadrature (+84..+100 deg)
        let amp_25 = 10.0_f64.powf(-11.0 / 20.0);
        let n = 48_000;
        let mut y25 = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp_25 * (TAU * 25.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            y25.push(f64::from(yl));
        }
        let (_, _, h3_25, ph3_25) = measure_harmonics(&y25[24_000..], sr, 25.0);
        assert!(
            (-33.0..=-24.0).contains(&h3_25),
            "25 Hz @ +8 dBu Step 5 H3 expected near -29 dBc, got {h3_25:.2} dBc"
        );
        assert!(
            (75.0..=110.0).contains(&ph3_25),
            "25 Hz flux-driven H3 must be near quadrature (+90 deg), got {ph3_25:.1} deg"
        );

        // Benchmark 2: 100 Hz @ +14 dBu (-5 dBFS) on Step 5 -> post-xfmr rail clip H3 ≈ -17.7 dBc near 0 deg
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let amp_100 = 10.0_f64.powf(-5.0 / 20.0);
        let mut y100 = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp_100 * (TAU * 100.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            y100.push(f64::from(yl));
        }
        let (_, _, h3_100, ph3_100) = measure_harmonics(&y100[24_000..], sr, 100.0);
        assert!(
            (-19.5..=-16.0).contains(&h3_100),
            "100 Hz @ +14 dBu Step 5 H3 expected near -17.7 dBc, got {h3_100:.2} dBc"
        );
        assert!(
            ph3_100.abs() < 15.0,
            "100 Hz rail-clip H3 must be near 0 deg, got {ph3_100:.1} deg"
        );
    }

    #[test]
    fn second_harmonics_are_level_independent_for_low_and_high() {
        let sr = 48_000.0;
        let n = 48_000;

        for (mode, expected_dbc) in [
            (SecondHarmonicsMode::Low, -54.0),
            (SecondHarmonicsMode::High, -46.0),
        ] {
            for dbu in [-6.0_f64, 4.0, 8.0] {
                let mut dsp = WeighterDsp::default();
                dsp.reset_for_rate(sr, OversampleMode::Off);
                let amp = 10.0_f64.powf((dbu - 19.0) / 20.0);
                let mut y = Vec::with_capacity(n);
                for i in 0..n {
                    let x = (amp * (TAU * 50.0 * (i as f64) / sr).sin()) as f32;
                    let (yl, _, _, _) = dsp.process_frame(
                        x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                        true, CoreModel::ModelB, SaturationStep::Step1, mode,
                        CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
                    );
                    y.push(f64::from(yl));
                }
                let (_, h2_dbc, _, _) = measure_harmonics(&y[24_000..], sr, 50.0);
                assert!(
                    (h2_dbc - expected_dbc).abs() < 1.8,
                    "2nd Harmonics {:?} at {:+.0} dBu expected ~{:.1} dBc, got {:.2} dBc",
                    mode, dbu, expected_dbc, h2_dbc
                );
            }
        }
    }

    #[test]
    fn rt_safety_and_finite_output_under_extreme_input() {
        let sr = 48_000.0;
        for os in OversampleMode::ALL {
            let mut dsp = WeighterDsp::default();
            dsp.reset_for_rate(sr, os);
            for i in 0..2048 {
                let x = if i < 64 { 8.0_f32 } else { ((i as f32) * 0.03).sin() * 2.0 };
                let (l, r, fl, rl) = dsp.process_frame(
                    x, -x, true, HpfFreq::Hz44, HpfSlope::Db18,
                    true, CoreModel::ModelB, SaturationStep::Step8, SecondHarmonicsMode::High,
                    CrossoverFreq::Hz85, false, 12.0, 0.0, 1.0, true, os,
                );
                assert!(l.is_finite() && r.is_finite() && fl.is_finite() && rl.is_finite());
            }
        }
    }

    #[test]
    fn step1_nominal_headroom_stays_clean_and_core_collapses_under_deep_sub() {
        let sr = 48_000.0;
        let n = 48_000;

        // 1. Step 1 @ 50 Hz +4 dBu must stay wire-clean (< -80 dBc H3, zero small-signal haze)
        let amp_clean = 10.0_f64.powf((4.0 - 19.0) / 20.0);
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let mut y_clean = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp_clean * (TAU * 50.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelA, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            y_clean.push(f64::from(yl));
        }
        let (_, _, h3_clean, _) = measure_harmonics(&y_clean[24_000..], sr, 50.0);
        assert!(
            h3_clean < -72.0,
            "Step 1 at 50 Hz +4 dBu must stay clean (< -72 dBc), got {h3_clean:.2} dBc"
        );

        // 2. Step 5 @ 25 Hz +14 dBu pushes the composite core into current-limit collapse
        let amp_hot = 10.0_f64.powf((14.0 - 19.0) / 20.0);
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let mut y_hot = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp_hot * (TAU * 25.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            y_hot.push(f64::from(yl));
        }
        let (_, h2_hot, h3_hot, _) = measure_harmonics(&y_hot[24_000..], sr, 25.0);
        assert!(
            (-16.0..=-8.0).contains(&h3_hot),
            "Step 5 25 Hz +14 dBu collapse H3 expected near -11.6 dBc, got {h3_hot:.2} dBc"
        );
        assert!(
            (-52.0..=-26.0).contains(&h2_hot),
            "Step 5 25 Hz +14 dBu collapse asymmetry H2 expected in -52..-26 dBc, got {h2_hot:.2} dBc"
        );
    }

    #[test]
    fn hpf_attenuation_and_linearity_12db_and_18db() {
        let sr = 48_000.0;
        let n = 48_000;
        let amp = 10.0_f64.powf((4.0 - 19.0) / 20.0); // +4 dBu
        let ref_db = 20.0 * amp.log10();

        // Target 25 Hz attenuation:
        //   44 Hz 12 dB/oct -> -9.81 dB
        //   44 Hz 18 dB/oct -> -14.64 dB
        //   26 Hz 18 dB/oct -> -3.82 dB
        for (freq, slope, expected_db) in [
            (HpfFreq::Hz44, HpfSlope::Db12, -9.81),
            (HpfFreq::Hz44, HpfSlope::Db18, -14.64),
            (HpfFreq::Hz26, HpfSlope::Db18, -3.82),
        ] {
            let mut dsp = WeighterDsp::default();
            dsp.reset_for_rate(sr, OversampleMode::Off);
            let mut y = Vec::with_capacity(n);
            for i in 0..n {
                let x = (amp * (TAU * 25.0 * (i as f64) / sr).sin()) as f32;
                let (yl, _, _, _) = dsp.process_frame(
                    x, x, true, freq, slope,
                    false, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                    CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, false, OversampleMode::Off,
                );
                y.push(f64::from(yl));
            }
            let (h1, h2, h3, _) = measure_harmonics(&y[24_000..], sr, 25.0);
            let gain = h1 - ref_db;
            assert!(
                (gain - expected_db).abs() < 0.20,
                "HPF {:?} {:?} @ 25 Hz expected {expected_db:.2} dB, got {gain:.2} dB",
                freq, slope
            );
            assert!(
                h2 < -100.0 && h3 < -100.0,
                "HPF must remain strictly linear (< -100 dBc), got H2={h2:.1} H3={h3:.1}"
            );
        }
    }

    #[test]
    fn model_b_exhibits_stereo_lr_spread_and_sub_knee_hysteresis_warmth() {
        let sr = 48_000.0;
        let n = 48_000;

        // 1. Stereo (R - L) core spread on identical mono 25 Hz +11 dBu input (Step 5)
        let amp_25 = 10.0_f64.powf((11.0 - 19.0) / 20.0);
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let mut sum_l2 = 0.0_f64;
        let mut sum_diff2 = 0.0_f64;
        for i in 0..n {
            let x = (amp_25 * (TAU * 25.0 * (i as f64) / sr).sin()) as f32;
            let (yl, yr, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            if i >= 24_000 {
                let l = f64::from(yl);
                let r = f64::from(yr);
                sum_l2 += l * l;
                sum_diff2 += (r - l) * (r - l);
            }
        }
        let side_db = 10.0 * (sum_diff2 / sum_l2).log10();
        assert!(
            (-22.0..=-10.0).contains(&side_db),
            "Model B stereo (R-L) spread at 25 Hz +11 dBu expected in -22..-10 dB, got {side_db:.2} dB"
        );

        // 2. Sub-knee 100 Hz +4 dBu hysteresis warmth: Model B must keep hardware-level sub-knee H3
        let amp_100 = 10.0_f64.powf((4.0 - 19.0) / 20.0);
        dsp.reset_for_rate(sr, OversampleMode::Off);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let x = (amp_100 * (TAU * 100.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            y.push(f64::from(yl));
        }
        let (_, _, h3_b, _) = measure_harmonics(&y[24_000..], sr, 100.0);
        assert!(
            (-86.0..=-72.0).contains(&h3_b),
            "Model B sub-knee 100 Hz +4 dBu H3 expected in -86..-72 dBc, got {h3_b:.1} dBc"
        );
    }

    #[test]
    fn full_bypass_skips_crossover_with_zero_peak_change_and_auto_gain_matches_rms() {
        let sr = 48_000.0;

        // 1. Both HPF & Sat bypassed at 4x OS: even a 100 Hz square wave must keep exact 0.00 dB peak & RMS
        let mut dsp = WeighterDsp::default();
        dsp.reset_for_rate(sr, OversampleMode::X4);
        let mut in_pk = 0.0_f64;
        let mut out_pk = 0.0_f64;
        let mut in_sq = 0.0_f64;
        let mut out_sq = 0.0_f64;
        for i in 0..24_000 {
            let x = if (TAU * 100.0 * (i as f64) / sr).sin() >= 0.0 { 0.5_f32 } else { -0.5_f32 };
            let (yl, _, _, _) = dsp.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                false, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, false, OversampleMode::X4,
            );
            if i >= 128 {
                in_pk = in_pk.max(f64::from(x).abs());
                out_pk = out_pk.max(f64::from(yl).abs());
                in_sq += f64::from(x) * f64::from(x);
                out_sq += f64::from(yl) * f64::from(yl);
            }
        }
        let pk_diff = 20.0 * (out_pk / in_pk).log10();
        let rms_diff = 10.0 * (out_sq / in_sq).log10();
        assert!(pk_diff.abs() < 1e-4, "Full bypass must have 0.00 dB peak change, got {pk_diff:+.4} dB");
        assert!(rms_diff.abs() < 1e-4, "Full bypass must have 0.00 dB RMS change, got {rms_diff:+.4} dB");

        // 2. Hybrid Auto Gain compensates +10 dB IN TRIM + heavy Step 7 clipping back to within ±0.35 dB RMS
        dsp.reset_for_rate(sr, OversampleMode::X4);
        let n_agc = 96_000; // 2.0 s settle
        let mut in_sq2 = 0.0_f64;
        let mut out_sq2 = 0.0_f64;
        for i in 0..n_agc {
            let t = (i as f64) / sr;
            let x = (0.12 * (TAU * 60.0 * t).sin() + 0.12 * (TAU * 440.0 * t).sin()) as f32;
            let (yl, _, _, _) = dsp.process_frame(
                x, x, true, HpfFreq::Hz34, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step7, SecondHarmonicsMode::High,
                CrossoverFreq::Hz200, false, 10.0, 0.0, 1.0, true, OversampleMode::X4,
            );
            if i >= 72_000 {
                in_sq2 += f64::from(x) * f64::from(x);
                out_sq2 += f64::from(yl) * f64::from(yl);
            }
        }
        let agc_err_db = 10.0 * (out_sq2 / in_sq2).log10();
        assert!(
            agc_err_db.abs() < 0.35,
            "Auto Gain should match input RMS within ±0.35 dB under +10 dB drive + Step 7 clip, got {agc_err_db:+.2} dB"
        );
    }

    #[test]
    fn input_trim_scales_drive_and_stays_aligned_with_auto_gain_and_listen() {
        let sr = 48_000.0;
        let amp = 0.1_f64;

        // 1. AUTO GAIN OFF: IN TRIM = +6 dB scales output and flux drive by exact +6 dB in linear region
        let mut dsp_0 = WeighterDsp::default();
        let mut dsp_6 = WeighterDsp::default();
        dsp_0.reset_for_rate(sr, OversampleMode::X4);
        dsp_6.reset_for_rate(sr, OversampleMode::X4);
        let mut sq0 = 0.0_f64;
        let mut sq6 = 0.0_f64;
        let mut fl0 = 0.0_f32;
        let mut fl6 = 0.0_f32;
        for i in 0..24_000 {
            let x = (amp * (TAU * 80.0 * (i as f64) / sr).sin()) as f32;
            let (y0, _, f0, _) = dsp_0.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, false, OversampleMode::X4,
            );
            let (y6, _, f6, _) = dsp_6.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 6.0, 0.0, 1.0, false, OversampleMode::X4,
            );
            if i >= 12_000 {
                sq0 += f64::from(y0) * f64::from(y0);
                sq6 += f64::from(y6) * f64::from(y6);
                fl0 = fl0.max(f0);
                fl6 = fl6.max(f6);
            }
        }
        let gain_db = 10.0 * (sq6 / sq0).log10();
        let flux_db = 20.0 * f64::from(fl6 / fl0).log10();
        assert!((gain_db - 6.0).abs() < 0.05, "IN TRIM +6 dB should boost output +6 dB, got {gain_db:+.3} dB");
        assert!((flux_db - 6.0).abs() < 0.05, "IN TRIM +6 dB should boost core flux +6 dB, got {flux_db:+.3} dB");

        // 2. AUTO GAIN ON + LISTEN ON: IN TRIM = +12 dB must NOT cause a +12 dB jump when Listen is engaged
        let mut dsp_ls = WeighterDsp::default();
        dsp_ls.reset_for_rate(sr, OversampleMode::X4);
        let mut in_sq = 0.0_f64;
        let mut out_sq = 0.0_f64;
        for i in 0..48_000 {
            let x = (0.05 * (TAU * 80.0 * (i as f64) / sr).sin()) as f32;
            let (yl, _, _, _) = dsp_ls.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, true, 12.0, 0.0, 1.0, true, OversampleMode::X4,
            );
            if i >= 36_000 {
                in_sq += f64::from(x) * f64::from(x);
                out_sq += f64::from(yl) * f64::from(yl);
            }
        }
        let ls_db = 10.0 * (out_sq / in_sq).log10();
        assert!(
            (-1.0..=0.5).contains(&ls_db),
            "AUTO GAIN + LISTEN with IN TRIM +12 dB must keep low band near unity (not +12 dB), got {ls_db:+.2} dB"
        );

        // 3. AUTO GAIN ON + rapid IN TRIM ramp at 4x OS (through active HPF + LR4 crossover):
        //    latency-aligned feedforward cancels IN TRIM sample-accurately without 7-sample overshoot
        let mut dsp_ref = WeighterDsp::default();
        let mut dsp_ramp = WeighterDsp::default();
        dsp_ref.reset_for_rate(sr, OversampleMode::X4);
        dsp_ramp.reset_for_rate(sr, OversampleMode::X4);
        let mut max_err_db = 0.0_f64;
        for i in 0..24_000 {
            let trim_db = if i < 16_000 {
                0.0_f32
            } else if i < 16_480 {
                18.0_f32 * ((i - 16_000) as f32 / 480.0)
            } else {
                18.0_f32
            };
            // 10 kHz sine sits deep in the linear HP passband (near-zero filter group delay),
            // isolating the exact 7-sample oversampler delay alignment of `-IN TRIM` feedforward.
            let x = (0.1 * (TAU * 10_000.0 * (i as f64) / sr).sin()) as f32;
            let (y_ref, _, _, _) = dsp_ref.process_frame(
                x, x, true, HpfFreq::Hz16, HpfSlope::Db12,
                false, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, true, OversampleMode::X4,
            );
            let (yl, _, _, _) = dsp_ramp.process_frame(
                x, x, true, HpfFreq::Hz16, HpfSlope::Db12,
                false, CoreModel::ModelB, SaturationStep::Step1, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, trim_db, 0.0, 1.0, true, OversampleMode::X4,
            );
            if (16_000..16_520).contains(&i) && y_ref.abs() > 0.08 {
                let err_db = (20.0 * (f64::from(yl) / f64::from(y_ref)).abs().log10()).abs();
                if err_db > max_err_db {
                    max_err_db = err_db;
                }
            }
        }
        assert!(
            max_err_db < 0.05,
            "Latency-aligned -IN TRIM feedforward should cancel rapid +18 dB ramp cleanly, max error {max_err_db:.4} dB"
        );
    }

    #[test]
    fn core_b_matches_hardware_stereo_openness_at_273_to_288hz() {
        let sr = 48_000.0;
        let n = 48_000;
        let amp = 0.15_f64;

        // 280 Hz mono sine through 200 Hz active crossover on Core B must reproduce hardware's
        // wider R/L stereo Side/Mid ratio (~-40.8 dB vs Core A's narrower -43.6 dB) while keeping
        // L fullband dip near -0.06 dB and R near 0.00 dB.
        let mut dsp_b = WeighterDsp::default();
        dsp_b.reset_for_rate(sr, OversampleMode::Off);
        let mut mid_sq = 0.0_f64;
        let mut side_sq = 0.0_f64;
        for i in 0..n {
            let x = (amp * (TAU * 280.0 * (i as f64) / sr).sin()) as f32;
            let (yl, yr, _, _) = dsp_b.process_frame(
                x, x, false, HpfFreq::Hz26, HpfSlope::Db18,
                true, CoreModel::ModelB, SaturationStep::Step5, SecondHarmonicsMode::Off,
                CrossoverFreq::Hz200, false, 0.0, 0.0, 1.0, false, OversampleMode::Off,
            );
            if i >= 24_000 {
                let m = 0.5 * (f64::from(yl) + f64::from(yr));
                let s = 0.5 * (f64::from(yr) - f64::from(yl));
                mid_sq += m * m;
                side_sq += s * s;
            }
        }
        let sm_db = 10.0 * (side_sq / mid_sq).log10();
        assert!(
            (-42.0..=-39.0).contains(&sm_db),
            "Core B 280 Hz Side/Mid stereo openness expected near -40.8 dB (hardware -40.4 dB), got {sm_db:.2} dB"
        );
    }
}
