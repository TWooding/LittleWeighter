//! Hardware-inspired faceplate UI for Little Weighter built with `truce-egui`.

use std::f32::consts::{FRAC_PI_4, PI};
use truce::prelude::*;
use truce_egui::EditorUi;

use crate::crossover::{CrossoverFreq, HpfFreq, HpfSlope};
use crate::dsp::{CoreModel, SecondHarmonicsMode};
use crate::oversample::OversampleMode;
use crate::{WeighterParams, WeighterParamsParamId as P};

pub const EDITOR_WIDTH: u32 = 860;
pub const EDITOR_HEIGHT: u32 = 310;

// Hardware-inspired Mammut matte-black + crimson LED palette
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(18, 18, 20);
const CARD_BG: egui::Color32 = egui::Color32::from_rgb(28, 28, 32);
const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(52, 52, 58);
const KNOB_BODY: egui::Color32 = egui::Color32::from_rgb(44, 44, 50);
const KNOB_RING: egui::Color32 = egui::Color32::from_rgb(78, 78, 86);
const ACCENT_RED: egui::Color32 = egui::Color32::from_rgb(228, 48, 42);
const LED_OFF: egui::Color32 = egui::Color32::from_rgb(54, 34, 34);
const LED_AMBER: egui::Color32 = egui::Color32::from_rgb(245, 178, 44);
const LED_GREEN: egui::Color32 = egui::Color32::from_rgb(72, 210, 112);
const LED_BLUE: egui::Color32 = egui::Color32::from_rgb(76, 168, 245);
const TEXT_WHITE: egui::Color32 = egui::Color32::from_rgb(236, 236, 240);
const TEXT_DIM: egui::Color32 = egui::Color32::from_rgb(142, 142, 152);

#[derive(Default)]
pub struct WeighterUi {
    smoothed_flux: f32,
    smoothed_rail: f32,
    drag_accum_hpf: f32,
    drag_accum_xover: f32,
    drag_accum_sat: f32,
}

impl EditorUi<WeighterParams> for WeighterUi {
    fn ui(&mut self, ui: &mut egui::Ui, state: &PluginContext<WeighterParams>) {
        ui.ctx().request_repaint();

        let (flux_raw, rail_raw, _in_pk, _out_pk) = state.params().telemetry.read();
        self.smoothed_flux = self.smoothed_flux * 0.80 + flux_raw * 0.20;
        self.smoothed_rail = self.smoothed_rail * 0.80 + rail_raw * 0.20;

        let full = ui.max_rect();
        let header = egui::Rect::from_min_max(full.min, egui::pos2(full.right(), full.top() + 44.0));
        {
            let painter = ui.painter();
            painter.rect_filled(full, 0.0, BG_PANEL);
            painter.rect_filled(header, 0.0, egui::Color32::from_rgb(12, 12, 14));
            painter.line_segment(
                [
                    egui::pos2(header.left(), header.bottom()),
                    egui::pos2(header.right(), header.bottom()),
                ],
                egui::Stroke::new(1.0, BORDER_SUBTLE),
            );
            painter.text(
                egui::pos2(header.left() + 18.0, header.center().y),
                egui::Align2::LEFT_CENTER,
                "LITTLE WEIGHTER",
                egui::FontId::proportional(18.0),
                ACCENT_RED,
            );
            painter.text(
                egui::pos2(header.left() + 190.0, header.center().y + 1.0),
                egui::Align2::LEFT_CENTER,
                "LOW-END SAT",
                egui::FontId::proportional(10.0),
                TEXT_DIM,
            );
        }

        // Top-right Model A/B switch + Oversampling pills (1x / 2x / 4x)
        let os_current = state.params().oversample.value();
        let model_current = state.params().core_model.value();
        let pill_w = 34.0;
        let pill_h = 22.0;
        let os_start_x = header.right() - 18.0 - (pill_w + 4.0) * 3.0;

        // Model A / B pills positioned cleanly left of OS
        let ab_w = 28.0;
        let mut mx = os_start_x - 36.0 - (ab_w + 4.0) * 2.0;
        ui.painter().text(
            egui::pos2(mx - 8.0, header.center().y),
            egui::Align2::RIGHT_CENTER,
            "CORE",
            egui::FontId::proportional(10.5),
            TEXT_DIM,
        );
        for (idx, mdl) in CoreModel::ALL.iter().enumerate() {
            let r = egui::Rect::from_min_size(
                egui::pos2(mx, header.center().y - pill_h * 0.5),
                egui::vec2(ab_w, pill_h),
            );
            let active = *mdl == model_current;
            let accent = if *mdl == CoreModel::ModelA { LED_AMBER } else { ACCENT_RED };
            let resp = draw_pill(ui, r, ("core_model", idx), mdl.label(), active, accent);
            if resp.clicked() {
                state.automate(P::CoreModel, idx as f64);
            }
            mx += ab_w + 4.0;
        }

        let mut px = os_start_x;
        ui.painter().text(
            egui::pos2(px - 8.0, header.center().y),
            egui::Align2::RIGHT_CENTER,
            "OS",
            egui::FontId::proportional(10.5),
            TEXT_DIM,
        );
        for (idx, mode) in OversampleMode::ALL.iter().enumerate() {
            let r = egui::Rect::from_min_size(
                egui::pos2(px, header.center().y - pill_h * 0.5),
                egui::vec2(pill_w, pill_h),
            );
            let active = *mode == os_current;
            let resp = draw_pill(ui, r, ("os", idx), mode.label(), active, ACCENT_RED);
            if resp.clicked() {
                state.automate(P::Oversample, idx as f64 / 2.0);
            }
            px += pill_w + 4.0;
        }

        // Main content area: 4 modular hardware sections matching Mammut left-to-right signal flow
        let body = egui::Rect::from_min_max(
            egui::pos2(full.left() + 14.0, header.bottom() + 12.0),
            egui::pos2(full.right() - 14.0, full.bottom() - 14.0),
        );

        let w_hpf = 186.0;
        let w_xover = 170.0;
        let w_sat = 274.0;
        let gap = 10.0;

        let sec_hpf = egui::Rect::from_min_max(
            body.min,
            egui::pos2(body.left() + w_hpf, body.bottom()),
        );
        let sec_xover = egui::Rect::from_min_max(
            egui::pos2(sec_hpf.right() + gap, body.top()),
            egui::pos2(sec_hpf.right() + gap + w_xover, body.bottom()),
        );
        let sec_sat = egui::Rect::from_min_max(
            egui::pos2(sec_xover.right() + gap, body.top()),
            egui::pos2(sec_xover.right() + gap + w_sat, body.bottom()),
        );
        let sec_io = egui::Rect::from_min_max(
            egui::pos2(sec_sat.right() + gap, body.top()),
            body.max,
        );

        {
            let painter = ui.painter();
            draw_section_card(painter, sec_hpf, "HIPASS");
            draw_section_card(painter, sec_xover, "CROSSOVER");
            draw_section_card(painter, sec_sat, "SATURATION");
            draw_section_card(painter, sec_io, "STAGE & TRIM");
        }

        self.draw_hpf_section(ui, state, sec_hpf);
        self.draw_crossover_section(ui, state, sec_xover);
        self.draw_saturation_section(ui, state, sec_sat);
        self.draw_io_section(ui, state, sec_io);
    }
}

impl WeighterUi {
    fn draw_hpf_section(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<WeighterParams>,
        rect: egui::Rect,
    ) {
        let hpf_on = state.params().hpf_on.value();
        let current = state.params().hpf_freq.value();
        let slope = state.params().hpf_slope.value();
        let center = egui::pos2(rect.center().x, rect.top() + 106.0);
        let radius = 34.0;

        // 6 stepped LEDs around arc matching Mammut HIPASS faceplate (16, 21, 26, 31, 34, 44 Hz)
        let start_ang = -2.55_f32;
        let end_ang = 0.25_f32;
        for (idx, freq) in HpfFreq::ALL.iter().enumerate() {
            let a = start_ang + (idx as f32 / 5.0) * (end_ang - start_ang);
            let led_pos = egui::pos2(
                center.x + (radius + 14.0) * a.cos(),
                center.y + (radius + 14.0) * a.sin(),
            );
            let lbl_pos = egui::pos2(
                center.x + (radius + 29.0) * a.cos(),
                center.y + (radius + 29.0) * a.sin(),
            );
            let hit = egui::Rect::from_center_size(lbl_pos, egui::vec2(24.0, 18.0))
                .union(egui::Rect::from_center_size(led_pos, egui::vec2(14.0, 14.0)));
            let led_resp =
                ui.interact(hit, ui.make_persistent_id(("hpf_led", idx)), egui::Sense::click());
            if led_resp.clicked() {
                state.automate(P::HpfFreq, idx as f64 / 5.0);
            }
            let active = *freq == current;
            let painter = ui.painter();
            painter.circle_filled(
                led_pos,
                if active { 4.4 } else { 3.6 },
                if hpf_on && active {
                    ACCENT_RED
                } else if active {
                    ACCENT_RED.gamma_multiply(0.45)
                } else if led_resp.hovered() {
                    TEXT_DIM
                } else {
                    LED_OFF
                },
            );
            painter.text(
                lbl_pos,
                egui::Align2::CENTER_CENTER,
                freq.label(),
                egui::FontId::proportional(10.0),
                if active || led_resp.hovered() { TEXT_WHITE } else { TEXT_DIM },
            );
        }
        ui.painter().text(
            egui::pos2(center.x, center.y + radius + 16.0),
            egui::Align2::CENTER_CENTER,
            "FREQ (Hz)",
            egui::FontId::proportional(10.0),
            TEXT_DIM,
        );

        let cur_idx = current.index();
        let cur_ang = start_ang + (cur_idx as f32 / 5.0) * (end_ang - start_ang);
        let resp = draw_rotary_knob(ui, center, radius, "hpf_knob", cur_ang);
        handle_stepped_knob_input(
            ui,
            &resp,
            state,
            P::HpfFreq,
            cur_idx,
            6,
            2,
            18.0,
            &mut self.drag_accum_hpf,
        );

        // Bottom controls: ON toggle + 12dB/18dB slope toggle
        let row_y = rect.bottom() - 36.0;
        let on_rect = egui::Rect::from_center_size(
            egui::pos2(rect.left() + 48.0, row_y),
            egui::vec2(64.0, 26.0),
        );
        let on_resp = draw_pill(
            ui,
            on_rect,
            "hpf_on_btn",
            if hpf_on { "ON" } else { "BYP" },
            hpf_on,
            ACCENT_RED,
        );
        if on_resp.clicked() {
            state.automate(P::HpfOn, if hpf_on { 0.0 } else { 1.0 });
        }

        let is_18 = slope == HpfSlope::Db18;
        let slp_rect = egui::Rect::from_center_size(
            egui::pos2(rect.right() - 52.0, row_y),
            egui::vec2(72.0, 26.0),
        );
        let slp_resp = draw_pill(
            ui,
            slp_rect,
            "hpf_slope_btn",
            slope.label(),
            is_18,
            ACCENT_RED,
        );
        if slp_resp.clicked() {
            state.automate(P::HpfSlope, if is_18 { 0.0 } else { 1.0 });
        }
    }

    fn draw_crossover_section(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<WeighterParams>,
        rect: egui::Rect,
    ) {
        let current = state.params().crossover.value();
        let center = egui::pos2(rect.center().x, rect.top() + 106.0);
        let radius = 34.0;

        // 4 stepped LEDs around upper arc matching Mammut faceplate (85, 100, 125, 200 Hz)
        let angles = [-2.25_f32, -1.80, -1.34, -0.89];
        for (idx, freq) in CrossoverFreq::ALL.iter().enumerate() {
            let a = angles[idx];
            let led_pos = egui::pos2(
                center.x + (radius + 14.0) * a.cos(),
                center.y + (radius + 14.0) * a.sin(),
            );
            let lbl_pos = egui::pos2(
                center.x + (radius + 29.0) * a.cos(),
                center.y + (radius + 29.0) * a.sin(),
            );
            let hit = egui::Rect::from_center_size(lbl_pos, egui::vec2(26.0, 20.0))
                .union(egui::Rect::from_center_size(led_pos, egui::vec2(14.0, 14.0)));
            let led_resp = ui.interact(hit, ui.make_persistent_id(("xover_led", idx)), egui::Sense::click());
            if led_resp.clicked() {
                state.automate(P::Crossover, idx as f64 / 3.0);
            }
            let active = *freq == current;
            let painter = ui.painter();
            painter.circle_filled(
                led_pos,
                if active { 4.4 } else { 3.8 },
                if active { ACCENT_RED } else if led_resp.hovered() { TEXT_DIM } else { LED_OFF },
            );
            painter.text(
                lbl_pos,
                egui::Align2::CENTER_CENTER,
                freq.label(),
                egui::FontId::proportional(10.5),
                if active || led_resp.hovered() { TEXT_WHITE } else { TEXT_DIM },
            );
        }
        ui.painter().text(
            egui::pos2(center.x, center.y + radius + 16.0),
            egui::Align2::CENTER_CENTER,
            "FREQ (Hz)",
            egui::FontId::proportional(10.0),
            TEXT_DIM,
        );

        let cur_idx = CrossoverFreq::ALL
            .iter()
            .position(|f| *f == current)
            .unwrap_or(3);
        let resp = draw_rotary_knob(ui, center, radius, "xover_knob", angles[cur_idx]);
        handle_stepped_knob_input(
            ui,
            &resp,
            state,
            P::Crossover,
            cur_idx,
            4,
            3,
            22.0,
            &mut self.drag_accum_xover,
        );

        // Listen button (mutes untouched high band)
        let listen = state.params().listen.value();
        let listen_rect = egui::Rect::from_center_size(
            egui::pos2(rect.center().x, rect.bottom() - 36.0),
            egui::vec2(104.0, 28.0),
        );
        let lresp = draw_pill(ui, listen_rect, "listen_btn", "LISTEN", listen, ACCENT_RED);
        if lresp.clicked() {
            state.automate(P::Listen, if listen { 0.0 } else { 1.0 });
        }
    }

    fn draw_saturation_section(
        &mut self,
        ui: &mut egui::Ui,
        state: &PluginContext<WeighterParams>,
        rect: egui::Rect,
    ) {
        let step = state.params().amount.value();
        let step_idx = step.index();
        let sat_on = state.params().sat_on.value();
        let h2_mode = state.params().second_harmonics.value();

        let center = egui::pos2(rect.center().x, rect.top() + 106.0);
        let radius = 40.0;
        let start_ang = PI * 0.75; // bottom-left
        let sweep = PI * 1.5; // 270 deg clockwise
        let row_y = rect.bottom() - 36.0;
        let h2_w = 42.0;

        for i in 0..8 {
            let frac = i as f32 / 7.0;
            let ang = start_ang + frac * sweep;
            let led_pos = egui::pos2(
                center.x + (radius + 15.0) * ang.cos(),
                center.y + (radius + 15.0) * ang.sin(),
            );
            let led_resp = ui.interact(
                egui::Rect::from_center_size(led_pos, egui::vec2(16.0, 16.0)),
                ui.make_persistent_id(("sat_led", i)),
                egui::Sense::click(),
            );
            if led_resp.clicked() {
                state.automate(P::Amount, i as f64 / 7.0);
            }
            let zone_color = match i {
                0..=1 => LED_GREEN,
                2..=3 => LED_BLUE,
                4..=5 => LED_AMBER,
                _ => ACCENT_RED,
            };
            let is_cur = i == step_idx;
            let col = if sat_on && is_cur {
                zone_color
            } else if led_resp.hovered() {
                zone_color.gamma_multiply(0.75)
            } else if sat_on && i < step_idx {
                zone_color.gamma_multiply(0.35)
            } else {
                LED_OFF
            };
            ui.painter()
                .circle_filled(led_pos, if is_cur || led_resp.hovered() { 4.8 } else { 3.5 }, col);
        }

        {
            let painter = ui.painter();
            painter.text(
                egui::pos2(center.x - radius - 22.0, center.y + radius * 0.75),
                egui::Align2::CENTER_CENTER,
                "Min",
                egui::FontId::proportional(10.0),
                TEXT_DIM,
            );
            painter.text(
                egui::pos2(center.x + radius + 22.0, center.y + radius * 0.75),
                egui::Align2::CENTER_CENTER,
                "Max",
                egui::FontId::proportional(10.0),
                TEXT_DIM,
            );
            painter.text(
                egui::pos2(center.x, center.y + radius + 16.0),
                egui::Align2::CENTER_CENTER,
                format!("STEP {}  ({})", step.label(), step.zone_hint()),
                egui::FontId::proportional(10.5),
                TEXT_WHITE,
            );
            painter.text(
                egui::pos2(rect.left() + 16.0 + (h2_w * 3.0 + 8.0) * 0.5, row_y - 20.0),
                egui::Align2::CENTER_CENTER,
                "2ND HARMONICS",
                egui::FontId::proportional(9.5),
                TEXT_DIM,
            );
        }

        let cur_ang = start_ang + (step_idx as f32 / 7.0) * sweep;
        let resp = draw_rotary_knob(ui, center, radius, "sat_amount_knob", cur_ang);
        handle_stepped_knob_input(
            ui,
            &resp,
            state,
            P::Amount,
            step_idx,
            8,
            0,
            16.0,
            &mut self.drag_accum_sat,
        );

        // Bottom controls: 2nd Harmonics (OFF / LOW / HIGH) + SAT ON toggle
        let mut hx = rect.left() + 16.0;
        for (idx, m) in SecondHarmonicsMode::ALL.iter().enumerate() {
            let r = egui::Rect::from_center_size(
                egui::pos2(hx + h2_w * 0.5, row_y),
                egui::vec2(h2_w, 26.0),
            );
            let active = *m == h2_mode;
            let resp = draw_pill(ui, r, ("h2", idx), m.label(), active, LED_AMBER);
            if resp.clicked() {
                state.automate(P::SecondHarmonics, idx as f64 / 2.0);
            }
            hx += h2_w + 4.0;
        }

        let on_rect = egui::Rect::from_center_size(
            egui::pos2(rect.right() - 52.0, row_y),
            egui::vec2(72.0, 26.0),
        );
        let on_resp = draw_pill(ui, on_rect, "sat_on", if sat_on { "ON" } else { "BYP" }, sat_on, ACCENT_RED);
        if on_resp.clicked() {
            state.automate(P::SatOn, if sat_on { 0.0 } else { 1.0 });
        }
    }

    fn draw_io_section(
        &self,
        ui: &mut egui::Ui,
        state: &PluginContext<WeighterParams>,
        rect: egui::Rect,
    ) {
        let painter = ui.painter();

        // Flux & Rail meters at top of section
        let bar_l = rect.left() + 16.0;
        let bar_r = rect.right() - 16.0;
        draw_meter_bar(
            painter,
            egui::Rect::from_min_max(egui::pos2(bar_l, rect.top() + 40.0), egui::pos2(bar_r, rect.top() + 48.0)),
            "CORE FLUX",
            (self.smoothed_flux / 1.15).clamp(0.0, 1.0),
            LED_AMBER,
        );
        draw_meter_bar(
            painter,
            egui::Rect::from_min_max(egui::pos2(bar_l, rect.top() + 66.0), egui::pos2(bar_r, rect.top() + 74.0)),
            "RAIL DRIVE",
            (self.smoothed_rail / 1.5).clamp(0.0, 1.0),
            ACCENT_RED,
        );

        // Input Trim, Output Trim, Mix sliders
        draw_slider_row(
            ui,
            state,
            P::InputTrim,
            0.5,
            egui::Rect::from_min_max(egui::pos2(bar_l, rect.top() + 90.0), egui::pos2(bar_r, rect.top() + 116.0)),
            "IN TRIM",
            format!("{:+.1} dB", state.params().input_trim.value()),
        );
        draw_slider_row(
            ui,
            state,
            P::OutputTrim,
            0.5,
            egui::Rect::from_min_max(egui::pos2(bar_l, rect.top() + 124.0), egui::pos2(bar_r, rect.top() + 150.0)),
            "OUT TRIM",
            format!("{:+.1} dB", state.params().output_trim.value()),
        );
        draw_slider_row(
            ui,
            state,
            P::Mix,
            1.0,
            egui::Rect::from_min_max(egui::pos2(bar_l, rect.top() + 158.0), egui::pos2(bar_r, rect.top() + 184.0)),
            "MIX",
            format!("{:.0}%", state.params().mix.value() * 100.0),
        );

        // Auto Gain toggle aligned horizontally with the bottom button row of the other 3 sections
        let auto_on = state.params().auto_gain.value();
        let auto_rect = egui::Rect::from_center_size(
            egui::pos2(rect.center().x, rect.bottom() - 36.0),
            egui::vec2(bar_r - bar_l, 26.0),
        );
        let auto_resp = draw_pill(ui, auto_rect, "auto_gain_btn", "AUTO GAIN", auto_on, LED_AMBER);
        if auto_resp.clicked() {
            state.automate(P::AutoGain, if auto_on { 0.0 } else { 1.0 });
        }
    }
}

fn draw_section_card(painter: &egui::Painter, rect: egui::Rect, title: &str) {
    painter.rect_filled(rect, 6.0, CARD_BG);
    painter.rect_stroke(rect, 6.0, egui::Stroke::new(1.0, BORDER_SUBTLE), egui::StrokeKind::Inside);
    painter.text(
        egui::pos2(rect.center().x, rect.top() + 16.0),
        egui::Align2::CENTER_CENTER,
        title,
        egui::FontId::proportional(10.5),
        TEXT_DIM,
    );
}

/// Smooth accumulated drag + mouse wheel + double/right-click reset for stepped rotary switches.
#[allow(clippy::too_many_arguments)]
fn handle_stepped_knob_input(
    ui: &egui::Ui,
    resp: &egui::Response,
    state: &PluginContext<WeighterParams>,
    param: P,
    cur_idx: usize,
    num_steps: usize,
    default_idx: usize,
    px_per_step: f32,
    accum: &mut f32,
) {
    let max_idx = num_steps - 1;
    let denom = max_idx as f64;

    if resp.drag_started_by(egui::PointerButton::Primary) {
        *accum = 0.0;
        state.begin_edit(param);
    }

    if resp.dragged_by(egui::PointerButton::Primary) {
        // Drag up or right increases; drag down or left decreases
        let delta = resp.drag_delta();
        *accum += -delta.y + delta.x * 0.5;
        let steps = (*accum / px_per_step).trunc() as isize;
        if steps != 0 {
            *accum -= (steps as f32) * px_per_step;
            let next = (cur_idx as isize + steps).clamp(0, max_idx as isize) as usize;
            if next != cur_idx {
                state.set_param(param, next as f64 / denom);
            }
        }
    }

    if resp.drag_stopped_by(egui::PointerButton::Primary) {
        *accum = 0.0;
        state.end_edit(param);
    }

    if resp.double_clicked() || resp.secondary_clicked() {
        state.automate(param, default_idx as f64 / denom);
    } else if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let dir: isize = if scroll_y > 0.0 { 1 } else { -1 };
            let next = (cur_idx as isize + dir).clamp(0, max_idx as isize) as usize;
            if next != cur_idx {
                state.automate(param, next as f64 / denom);
            }
        }
    }
}

fn draw_rotary_knob(
    ui: &mut egui::Ui,
    center: egui::Pos2,
    radius: f32,
    id_str: &'static str,
    pointer_angle: f32,
) -> egui::Response {
    let rect = egui::Rect::from_center_size(center, egui::vec2(radius * 2.0, radius * 2.0));
    let resp = ui.interact(rect, ui.make_persistent_id(id_str), egui::Sense::click_and_drag());
    let painter = ui.painter();

    painter.circle_filled(center, radius, KNOB_BODY);
    painter.circle_stroke(
        center,
        radius,
        egui::Stroke::new(2.0, if resp.hovered() { TEXT_WHITE } else { KNOB_RING }),
    );
    // Custom Mammut scalloped indents hint (subtle inner ring)
    painter.circle_stroke(center, radius * 0.72, egui::Stroke::new(1.0, BORDER_SUBTLE));

    let p0 = egui::pos2(
        center.x + (radius * 0.25) * pointer_angle.cos(),
        center.y + (radius * 0.25) * pointer_angle.sin(),
    );
    let p1 = egui::pos2(
        center.x + (radius * 0.85) * pointer_angle.cos(),
        center.y + (radius * 0.85) * pointer_angle.sin(),
    );
    painter.line_segment([p0, p1], egui::Stroke::new(2.5, ACCENT_RED));
    let _ = FRAC_PI_4;
    resp
}

fn draw_pill(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    id: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    active: bool,
    accent: egui::Color32,
) -> egui::Response {
    let resp = ui.interact(rect, ui.make_persistent_id(id), egui::Sense::click());
    let painter = ui.painter();
    let bg = if active {
        accent
    } else if resp.hovered() {
        egui::Color32::from_rgb(50, 50, 56)
    } else {
        egui::Color32::from_rgb(36, 36, 42)
    };
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, egui::Stroke::new(1.0, BORDER_SUBTLE), egui::StrokeKind::Inside);
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.5),
        if active { BG_PANEL } else { TEXT_WHITE },
    );
    resp
}

fn draw_meter_bar(
    painter: &egui::Painter,
    rect: egui::Rect,
    label: &str,
    norm: f32,
    color: egui::Color32,
) {
    painter.text(
        egui::pos2(rect.left(), rect.top() - 7.0),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(9.5),
        TEXT_DIM,
    );
    painter.rect_filled(rect, 3.0, BG_PANEL);
    let fill_w = rect.width() * norm.clamp(0.0, 1.0);
    if fill_w > 0.5 {
        let fill = egui::Rect::from_min_size(rect.min, egui::vec2(fill_w, rect.height()));
        painter.rect_filled(fill, 3.0, color);
    }
    painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0, BORDER_SUBTLE), egui::StrokeKind::Inside);
}

fn draw_slider_row(
    ui: &mut egui::Ui,
    state: &PluginContext<WeighterParams>,
    param: P,
    default_norm: f64,
    rect: egui::Rect,
    label: &str,
    val_text: String,
) {
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.left(), rect.top() + 14.0),
        egui::pos2(rect.right(), rect.bottom()),
    );
    // Full-row hit box (`26 px` tall) makes grabbing reliable without pixel hunting
    let resp = ui.interact(
        rect,
        ui.make_persistent_id(("slider", label)),
        egui::Sense::click_and_drag(),
    );

    if resp.hovered() || resp.dragged_by(egui::PointerButton::Primary) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let mut norm = f64::from(state.get_param(param));
    let fine = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl);

    if resp.drag_started_by(egui::PointerButton::Primary) {
        state.begin_edit(param);
    }
    if resp.dragged_by(egui::PointerButton::Primary) {
        let delta = resp.drag_delta();
        let move_px = f64::from(delta.x - delta.y * 0.35);
        if move_px.abs() > 0.0 {
            // Smooth relative drag (~280 px full sweep; 6x finer with Shift/Ctrl held)
            let span_px = if fine { 1680.0 } else { 280.0 };
            norm = (norm + move_px / span_px).clamp(0.0, 1.0);
            state.set_param(param, norm);
        }
    }
    if resp.drag_stopped_by(egui::PointerButton::Primary) {
        state.end_edit(param);
    }

    if resp.double_clicked() || resp.secondary_clicked() {
        norm = default_norm;
        state.automate(param, default_norm);
    } else if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            // Scroll wheel nudges smoothly (~0.5 dB normal, ~0.1 dB with Shift/Ctrl)
            let step = if fine { 0.1 / 36.0 } else { 0.5 / 36.0 };
            let dir = if scroll_y > 0.0 { 1.0 } else { -1.0 };
            norm = (norm + dir * step).clamp(0.0, 1.0);
            state.automate(param, norm);
        }
    }

    let active = resp.hovered() || resp.dragged_by(egui::PointerButton::Primary);
    let painter = ui.painter();
    painter.text(
        egui::pos2(rect.left(), rect.top() + 5.0),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(9.5),
        if active { TEXT_WHITE } else { TEXT_DIM },
    );
    painter.text(
        egui::pos2(rect.right(), rect.top() + 5.0),
        egui::Align2::RIGHT_CENTER,
        val_text,
        egui::FontId::proportional(10.0),
        TEXT_WHITE,
    );
    painter.rect_filled(track, 3.0, BG_PANEL);

    let norm_f = (norm as f32).clamp(0.0, 1.0);
    let fill_w = track.width() * norm_f;
    if fill_w > 0.5 {
        painter.rect_filled(
            egui::Rect::from_min_size(track.min, egui::vec2(fill_w, track.height())),
            3.0,
            ACCENT_RED,
        );
    }

    // Center 0 dB reference tick for bipolar sliders (IN TRIM / OUT TRIM)
    if (default_norm - 0.5).abs() < 1e-6 {
        let cx = track.center().x;
        painter.line_segment(
            [egui::pos2(cx, track.top() + 1.0), egui::pos2(cx, track.bottom() - 1.0)],
            egui::Stroke::new(1.0, KNOB_RING),
        );
    }

    // Crisp handle line at current value for tactile drag feedback
    let hx = (track.left() + fill_w).clamp(track.left() + 1.5, track.right() - 1.5);
    painter.line_segment(
        [egui::pos2(hx, track.top() + 1.0), egui::pos2(hx, track.bottom() - 1.0)],
        egui::Stroke::new(if active { 2.0 } else { 1.5 }, TEXT_WHITE),
    );

    painter.rect_stroke(
        track,
        3.0,
        egui::Stroke::new(1.0, if active { KNOB_RING } else { BORDER_SUBTLE }),
        egui::StrokeKind::Inside,
    );
}
