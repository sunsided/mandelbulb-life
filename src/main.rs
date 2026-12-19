//! Mandelbulb Life: the shader-playground Mandelbulb, voxelized into a 128³ grid and
//! evolved by a 3D cellular automaton on the GPU.
//!
//! Drag to orbit, scroll to zoom. Keys: `Space` pause, `R` reseed, `N` one step while
//! paused, `M` metaballs, `H` hide the panel, `Esc` quits (desktop).
//!
//! Needs compute shaders: WebGPU in the browser, not WebGL2.
//!
//! Desktop only: `mandelbulb-life --shot <png> [--blobs]` lets the automaton run for a few
//! seconds without the panel, saves a screenshot and exits.

#![forbid(unsafe_code)]

mod life;
mod rules;

use std::f32::consts::FRAC_PI_2;

use game_toolkit::prelude::egui;
use game_toolkit::prelude::*;

use crate::life::{Life, Params};
use crate::rules::RULES;

/// Radians of orbit per pixel dragged.
const DRAG_SPEED: f32 = 0.008;

/// Radians per second the camera turns while auto-spin is on.
const SPIN_SPEED: f32 = 0.15;

/// Most generations computed in one frame, so a slow frame cannot snowball.
const MAX_STEPS_PER_FRAME: u32 = 4;

/// Settings the panel edits.
#[expect(clippy::struct_excessive_bools, reason = "independent panel toggles")]
struct Settings {
    /// Index into [`RULES`].
    rule: usize,
    /// Generations per second.
    speed: f32,
    /// Evolution stopped.
    paused: bool,
    /// Camera turns by itself when not dragged.
    spin: bool,
    /// Mandelbulb power for the next seed.
    power: f32,
    /// Fraction of bulb cells seeded alive.
    density: f32,
    /// Habitat half-width in cells around the bulb's surface; 0 is unconfined.
    band: u32,
    /// Palette shift in turns.
    hue: f32,
    /// Glow strength.
    glow: f32,
    /// Draw cells as metaballs instead of blocks.
    blobs: bool,
    /// Panel shown.
    visible: bool,
}

/// The app: simulation, camera and panel state.
struct App {
    /// egui integration.
    ui: Ui,
    /// The automaton on the GPU.
    life: Life,
    /// Panel settings.
    settings: Settings,
    /// Orbit heading in radians.
    yaw: f32,
    /// Orbit elevation in radians.
    pitch: f32,
    /// Camera distance from the grid centre.
    distance: f32,
    /// Generations computed since the last seed.
    generation: u64,
    /// Fractional generations owed to the clock.
    pending: f32,
    /// Seed counter, so each reseed thins differently.
    seed: u32,
    /// Reseed before the next frame.
    reseed: bool,
    /// Single steps requested while paused.
    single_steps: u32,
    /// egui holds the pointer or keyboard.
    ui_busy: (bool, bool),
    /// Screenshot path from `--shot`, and frames left until it is taken.
    shot: Option<(String, u32)>,
}

/// Frames the automaton runs before a `--shot` screenshot.
const SHOT_DELAY: u32 = 300;

impl Game for App {
    fn init(ctx: &mut Context) -> Result<Self> {
        let shot = flag_value("--shot").map(|path| (path, SHOT_DELAY));
        Ok(Self {
            ui: Ui::new(&ctx.gfx)?,
            life: Life::new(&ctx.gfx),
            settings: Settings {
                rule: 0,
                speed: 8.0,
                paused: false,
                spin: true,
                power: 8.0,
                density: 0.5,
                band: 4,
                hue: 0.6,
                glow: 0.6,
                blobs: has_flag("--blobs"),
                visible: shot.is_none(),
            },
            yaw: 0.6,
            pitch: 0.35,
            distance: 3.1,
            generation: 0,
            pending: 0.0,
            seed: 0,
            reseed: true,
            single_steps: 0,
            ui_busy: (false, false),
            shot,
        })
    }

    fn raw_window_event(&mut self, _ctx: &mut Context, event: &winit::event::WindowEvent) -> bool {
        self.ui.on_window_event(event)
    }

    fn update(&mut self, ctx: &mut Context, dt: f32) {
        self.handle_keys(ctx);
        self.take_shot(ctx);
        self.orbit(&ctx.input, dt);

        let params = self.params(ctx.gfx.size());
        self.life.set_params(&ctx.gfx, &params);
        if self.reseed {
            self.reseed = false;
            self.life.reseed(&ctx.gfx);
            self.generation = 0;
            self.pending = 0.0;
        }

        let steps = if self.settings.paused {
            std::mem::take(&mut self.single_steps)
        } else {
            self.pending += dt * self.settings.speed;
            let due = self.pending.floor();
            self.pending -= due;
            float_to_u32(due).min(MAX_STEPS_PER_FRAME)
        };
        self.life.step(&ctx.gfx, steps);
        self.generation += u64::from(steps);
    }

    fn render(&mut self, ctx: &mut Context, frame: &mut Frame) {
        frame.painter(&mut ctx.gfx).clear([0.0, 0.0, 0.0, 1.0]);
        self.life.draw(&mut ctx.gfx, frame);

        let mut ui_busy = self.ui_busy;
        let (settings, generation) = (&mut self.settings, self.generation);
        let mut reseed = false;
        let mut step = false;
        self.ui.run(&mut ctx.gfx, frame, |ectx| {
            if settings.visible {
                (reseed, step) = panel(ectx, settings, generation);
            }
            ui_busy = (
                ectx.egui_wants_pointer_input() || ectx.is_pointer_over_egui(),
                ectx.egui_wants_keyboard_input(),
            );
        });
        self.ui_busy = ui_busy;
        self.reseed |= reseed;
        self.single_steps += u32::from(step);
    }
}

impl App {
    /// Global shortcuts, ignored while a text field has the keyboard.
    fn handle_keys(&mut self, ctx: &mut Context) {
        if self.ui_busy.1 {
            return;
        }

        let input = &ctx.input;
        if input.key_pressed(Key::KeyH) || input.key_pressed(Key::F1) {
            self.settings.visible = !self.settings.visible;
        }
        if input.key_pressed(Key::Space) {
            self.settings.paused = !self.settings.paused;
        }
        if input.key_pressed(Key::KeyM) {
            self.settings.blobs = !self.settings.blobs;
        }
        if input.key_pressed(Key::KeyR) {
            self.reseed = true;
        }
        if input.key_pressed(Key::KeyN) && self.settings.paused {
            self.single_steps += 1;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if ctx.input.key_pressed(Key::F12) {
                ctx.gfx.request_screenshot("screenshot.png");
            }

            if ctx.input.key_pressed(Key::Escape) {
                ctx.quit();
            }
        }
    }

    /// Count down a `--shot`, take it, and quit the frame after.
    fn take_shot(&mut self, ctx: &mut Context) {
        let Some((path, frames)) = &mut self.shot else {
            return;
        };

        match *frames {
            0 => ctx.quit(),
            1 => ctx.gfx.request_screenshot(path.as_str()),
            _ => {}
        }
        *frames = frames.saturating_sub(1);
    }

    /// Drag to orbit, scroll to zoom, otherwise spin slowly.
    fn orbit(&mut self, input: &Input, dt: f32) {
        let pointer_free = !self.ui_busy.0;
        if pointer_free && input.mouse_held(MouseButton::Left) {
            let (dx, dy) = input.mouse_delta();
            self.yaw -= dx * DRAG_SPEED;
            self.pitch = (self.pitch + dy * DRAG_SPEED).clamp(-FRAC_PI_2 + 0.05, FRAC_PI_2 - 0.05);
        } else if self.settings.spin {
            self.yaw += dt * SPIN_SPEED;
        }

        if pointer_free {
            let (_, wheel) = input.scroll();
            // Outside the grid's bounding sphere (√3 · 1.25), so the march starts at a face.
            self.distance = (self.distance * (1.0 - wheel * 0.1)).clamp(2.2, 8.0);
        }
    }

    /// The shader uniform for this frame.
    fn params(&mut self, (width, height): (u32, u32)) -> Params {
        let s = &self.settings;
        let (survive, birth, states) = RULES[s.rule].masks();
        let forward = [
            -self.pitch.cos() * self.yaw.sin(),
            -self.pitch.sin(),
            -self.pitch.cos() * self.yaw.cos(),
        ];
        let right = normalize(cross([0.0, 1.0, 0.0], forward));
        let up = cross(forward, right);
        let row = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        if self.reseed {
            self.seed = self.seed.wrapping_add(1);
        }

        Params {
            eye: row(forward.map(|f| -f * self.distance), 0.0),
            right: row(right, 0.0),
            up: row(up, 0.0),
            forward: row(forward, 0.0),
            size: [u32_to_float(width.max(1)), u32_to_float(height.max(1))],
            power: s.power,
            glow: s.glow,
            hue: s.hue,
            density: s.density,
            band: s.band,
            survive,
            birth,
            states,
            seed: self.seed.wrapping_mul(0x9E37_79B9),
            blobs: u32::from(s.blobs),
        }
    }
}

/// The settings window; returns whether Reseed and Step were clicked.
fn panel(ctx: &egui::Context, s: &mut Settings, generation: u64) -> (bool, bool) {
    let mut clicked = (false, false);
    egui::Window::new("Mandelbulb Life")
        .default_pos([16.0, 16.0])
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(format!("Generation {generation}"));
            egui::ComboBox::from_label("Rule")
                .selected_text(RULES[s.rule].name)
                .show_ui(ui, |ui| {
                    for (i, rule) in RULES.iter().enumerate() {
                        ui.selectable_value(&mut s.rule, i, rule.name)
                            .on_hover_text(rule.notation);
                    }
                });
            ui.label(RULES[s.rule].notation);
            ui.add(egui::Slider::new(&mut s.speed, 0.5..=30.0).text("generations/s"));
            ui.horizontal(|ui| {
                ui.checkbox(&mut s.paused, "Paused");
                clicked.1 = ui.add_enabled(s.paused, egui::Button::new("Step")).clicked();
                ui.checkbox(&mut s.spin, "Spin");
            });

            ui.separator();
            ui.label("Seed (applies on reseed)");
            ui.add(egui::Slider::new(&mut s.power, 2.0..=12.0).text("power"));
            ui.add(egui::Slider::new(&mut s.density, 0.05..=1.0).text("density"));
            ui.add(egui::Slider::new(&mut s.band, 0..=12).text("habitat"))
                .on_hover_text("Births only within this many cells of the bulb's surface; 0 is unconfined and most rules then flood the grid or die out");
            clicked.0 = ui.button("Reseed (R)").clicked();

            ui.separator();
            ui.add(egui::Slider::new(&mut s.hue, 0.0..=1.0).text("hue"));
            ui.add(egui::Slider::new(&mut s.glow, 0.0..=2.0).text("glow"));
            ui.checkbox(&mut s.blobs, "Metaballs (M)");
            ui.small("Drag: orbit · scroll: zoom · Space: pause · N: step · H: hide");
        });
    clicked
}

/// Whether the command line has `flag`.
fn has_flag(flag: &str) -> bool {
    std::env::args().any(|a| a == flag)
}

/// The argument after `flag` on the command line.
fn flag_value(flag: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != flag).nth(1)
}

/// A non-negative whole float as `u32`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "callers pass small non-negative whole numbers"
)]
fn float_to_u32(x: f32) -> u32 {
    x as u32
}

/// A window dimension as `f32`.
#[expect(
    clippy::cast_precision_loss,
    reason = "window sizes are far below 2^24 pixels"
)]
fn u32_to_float(x: u32) -> f32 {
    x as f32
}

/// The cross product `a × b`.
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `v` scaled to unit length; zero stays zero.
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 { v.map(|c| c / len) } else { v }
}

/// Start the app.
fn main() -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    run::<App>(AppConfig {
        title: "Mandelbulb Life".into(),
        width: 1280,
        height: 800,
        canvas_id: Some("game".into()),
        web_css_size: true,
        web_preload: Some(Vec::new()),
        ..Default::default()
    })
}
