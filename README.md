# Little Weighter

![Little Weighter GUI](docs/screenshot.png)

Little Weighter is a low-end high-pass filter and transformer saturation plugin (VST3, CLAP, VST2, LV2, Standalone) inspired by the high-pass filter, crossover, and saturation stages of the Zombierec Mammut Low End Shaper.

## How It Shapes Sound

Little Weighter processes audio in three stages from left to right:

1. **Input High-Pass Filter (`HIPASS`):**
   Removes subsonic content before the crossover. `12 dB/oct` gives a gentle roll-off; `18 dB/oct` uses a slightly underdamped 3rd-order curve that tightens kick and bass transients around the cutoff.
2. **24 dB/oct Crossover (`CROSSOVER`):**
   Splits the signal into low and high bands. Everything above the crossover frequency passes through dry and unprocessed, keeping the midrange and top end clean.
3. **Low-Band Transformer Saturation (`SATURATION`):**
   Only the low band passes through a modeled steel/nickel transformer core and optional 2nd-harmonic stage, then recombines with the dry high band.
   - Lower steps add subtle weight and odd-order harmonics (3rd, 5th, 7th) that help kicks and sub-bass cut through on smaller speakers.
   - Higher steps drive the core into denser saturation and clipping on deep low-end peaks.
   - **2nd Harmonics (`LOW` / `HIGH`)** adds level-independent even-order warmth to the low band.

## Controls

### `HIPASS`
- **FREQ (`16 / 21 / 26 / 31 / 34 / 44 Hz`):** High-pass cutoff frequency before the crossover.
- **SLOPE (`12 dB` / `18 dB`):** Switches between 12 dB/oct and 18 dB/oct roll-off.
- **ON / BYP:** Engages or bypasses the high-pass filter.

### `CROSSOVER`
- **FREQ (`85 / 100 / 125 / 200 Hz`):** Cutoff between the processed low band and the dry high band.
- **LISTEN:** Solos the processed low band.

### `SATURATION`
- **AMOUNT (`1 Min` to `8 Max`):** 8-step level-compensated drive into the transformer:
  - **Steps 1–3 (Green):** Light saturation for hot signals (+14 dBu range).
  - **Steps 3–5 (Blue):** Moderate saturation (+8 dBu range).
  - **Steps 5–7 (Amber):** Heavier drive (+4 dBu range).
  - **Steps 6–8 (Red):** Overdrive and hard clipping (0 dBu range).
- **2ND HARMONICS (`OFF / LOW / HIGH`):** Blends level-independent even harmonics into the low band.
- **ON / BYP:** Engages or bypasses the saturation stage while leaving `HIPASS` and `CROSSOVER` active.

### `STAGE & TRIM`
- **CORE FLUX / RAIL DRIVE:** Shows transformer core flux drive and output stage clipping.
- **IN TRIM / OUT TRIM (`-18` to `+18 dB`):** Input drive trim and output level trim.
- **MIX (`0–100%`):** Dry/wet parallel blend.
- **AUTO GAIN:** Automatically compensates output loudness for `IN TRIM`, clipping, and high-pass level changes (bypassed in `LISTEN` mode; `OUT TRIM` stays active as a fine offset).
- **CORE (`A / B`):** Switches between two wideband stereo transformer voicings (`B` default):
  - **A:** Cleaner, open wideband stereo core driven primarily by magnetic flux and hysteresis.
  - **B:** Adds subtle voltage-domain driver and output-stage thickness with a slightly crisper rail corner.
- **OS (`1x / 2x / 4x`):** Oversampling for alias-free harmonics at heavier drive settings.

## Starting Points

- **Mix Bus:** `HIPASS = 21–26 Hz (18 dB)`, `CROSSOVER = 85 Hz`, `AMOUNT = Step 1–2`, `2ND HARMONICS = OFF` or `LOW`.
- **Kick & 808:** `HIPASS = 26 Hz (18 dB)`, `CROSSOVER = 100–125 Hz`, `AMOUNT = Step 2–4` (use `LISTEN` to set the harmonic edge).
- **Thin Bass:** `HIPASS = 31–34 Hz (18 dB)`, `CROSSOVER = 200 Hz`, `AMOUNT = Step 5–6`, `2ND HARMONICS = HIGH`.

## Building from Source

Requires Rust (`cargo`) and `cargo-truce`:

```bash
cargo test --features rt-paranoid
cargo truce install --vst3
```
