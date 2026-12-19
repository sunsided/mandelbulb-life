//! The automaton on the GPU: two cell buffers that compute passes ping-pong between, and a
//! full-screen pass that ray-marches the newest one.
//!
//! ```mermaid
//! flowchart LR
//!     seed[seed: voxelize the bulb] --> a[cells A]
//!     a -->|step| b[cells B] -->|step| a
//!     a & b -->|newest| draw[draw: march the voxels]
//! ```

use std::cell::OnceCell;
use std::rc::Rc;

use game_toolkit::prelude::*;

/// Cells per grid edge; must match `N` in the shader.
const N: u32 = 128;

/// Edge length of a compute workgroup; must match `@workgroup_size` in the shader.
const WORKGROUP: u32 = 4;

/// The shader: seed and step compute entry points plus the drawing pass.
const WGSL: &str = include_str!("../shaders/life.wgsl");

/// The shader's `Params` uniform block, laid out for WGSL (whole 16-byte rows).
#[repr(C)]
#[derive(Copy, Clone, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    /// Camera position in grid space, `w` unused.
    pub eye: [f32; 4],
    /// Unit camera axes, `w` unused.
    pub right: [f32; 4],
    /// See `right`.
    pub up: [f32; 4],
    /// See `right`; points from the eye into the scene.
    pub forward: [f32; 4],
    /// Target size in pixels.
    pub size: [f32; 2],
    /// Mandelbulb power.
    pub power: f32,
    /// Strength of the glow around the cells.
    pub glow: f32,
    /// Palette shift in turns.
    pub hue: f32,
    /// Probability that a cell inside the bulb starts alive.
    pub density: f32,
    /// Habitat half-width in cells around the bulb's surface: births happen only there.
    /// 0 lets cells be born anywhere in the grid.
    pub band: u32,
    /// Bit `n` set: an alive cell with `n` alive neighbours survives.
    pub survive: u32,
    /// Bit `n` set: a dead cell with `n` alive neighbours is born.
    pub birth: u32,
    /// Number of cell states, dead and alive included (2 is plain Life).
    pub states: u32,
    /// Varies the seed's random thinning.
    pub seed: u32,
    /// 1 draws the cells as metaballs, 0 as blocks.
    pub blobs: u32,
}

/// Cell buffers, pipelines and the binding between them.
pub struct Life {
    /// Bind group `i` reads buffer `i` and writes the other one.
    groups: [wgpu::BindGroup; 2],
    /// Shared layout of `groups`.
    layout: wgpu::BindGroupLayout,
    /// The [`Params`] block.
    uniform: wgpu::Buffer,
    /// The shader, kept for building the draw pipeline once the target format is known.
    module: wgpu::ShaderModule,
    /// Voxelizes the bulb.
    seed: wgpu::ComputePipeline,
    /// Advances one generation.
    step: wgpu::ComputePipeline,
    /// The draw pipeline, built in the first frame for the target's format.
    draw: Rc<OnceCell<wgpu::RenderPipeline>>,
    /// Index of the buffer holding the newest generation.
    current: usize,
}

impl Life {
    /// Allocate the grid (all dead) and build the compute pipelines.
    pub fn new(gfx: &Graphics) -> Self {
        let device = gfx.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("life"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("life"),
            entries: &[
                storage(0, true),
                wgpu::BindGroupLayoutEntry {
                    // Writable storage is not allowed in fragment shaders.
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ..storage(1, false)
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cells = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("life cells"),
                size: u64::from(N * N * N) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let buffers = [cells(), cells()];
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("life params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = |read: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("life"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers[read].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers[1 - read].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        };
        let groups = [group(0), group(1)];
        let pipeline_layout = pipeline_layout(device, &layout);
        let compute = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            seed: compute("seed"),
            step: compute("step"),
            groups,
            layout,
            uniform,
            module,
            draw: Rc::default(),
            current: 0,
        }
    }

    /// Upload `params` for the next seed, steps and draw.
    pub fn set_params(&self, gfx: &Graphics, params: &Params) {
        gfx.queue()
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(params));
    }

    /// Replace the grid with a fresh voxelization of the bulb.
    pub fn reseed(&mut self, gfx: &Graphics) {
        self.dispatch(gfx, &self.seed.clone(), 1);
    }

    /// Advance `generations` generations.
    pub fn step(&mut self, gfx: &Graphics, generations: u32) {
        self.dispatch(gfx, &self.step.clone(), generations);
    }

    /// Run `pipeline` `times` times, each pass writing the buffer the last one read.
    fn dispatch(&mut self, gfx: &Graphics, pipeline: &wgpu::ComputePipeline, times: u32) {
        if times == 0 {
            return;
        }

        let mut encoder = gfx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("life"),
            });
        for _ in 0..times {
            // One pass per generation: wgpu orders the buffer writes between passes.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.groups[self.current], &[]);
            pass.dispatch_workgroups(N / WORKGROUP, N / WORKGROUP, N / WORKGROUP);
            drop(pass);
            self.current = 1 - self.current;
        }
        gfx.queue().submit([encoder.finish()]);
    }

    /// Queue the full-screen march over everything drawn so far in `frame`.
    pub fn draw(&self, gfx: &mut Graphics, frame: &mut Frame) {
        let group = self.groups[self.current].clone();
        let (draw, layout, module) = (self.draw.clone(), self.layout.clone(), self.module.clone());
        frame.custom(gfx, move |pass| {
            let pipeline = draw
                .get_or_init(|| draw_pipeline(pass, &layout, &module))
                .clone();
            let mut rp = pass.begin_render_pass("life");
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &group, &[]);
            rp.draw(0..3, 0..1);
        });
    }
}

/// The pipeline layout every entry point shares.
fn pipeline_layout(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("life"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    })
}

/// The full-screen draw pipeline, matching `pass`'s target.
fn draw_pipeline(
    pass: &CustomPass<'_>,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    pass.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("life draw"),
            layout: Some(&pipeline_layout(pass.device, layout)),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(pass.format().into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: pass.depth_stencil(),
            multisample: pass.multisample(),
            multiview_mask: None,
            cache: None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Rust mirror matches the WGSL block's 112 bytes and the grid divides evenly.
    #[test]
    fn layout_matches_shader() {
        assert_eq!(std::mem::size_of::<Params>(), 112);
        assert_eq!(N % WORKGROUP, 0);
        assert!(WGSL.contains(&format!("const N: i32 = {N};")));
        assert!(WGSL.contains(&format!(
            "@workgroup_size({WORKGROUP}, {WORKGROUP}, {WORKGROUP})"
        )));
    }
}
