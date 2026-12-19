// Mandelbulb Life: the power-n Mandelbulb voxelized into a cube grid, then evolved with a
// 3D "Generations" cellular automaton on the 26-cell Moore neighbourhood, and drawn by
// marching the voxel grid with the shading of the shader-playground Mandelbulb.
//
// Cell states: 0 dead, 1 alive, 2..states-1 dying (counting up, then dead). Only alive
// cells count as neighbours, and only dead cells can be born. A free-running rule floods
// the grid or dies out, so births can be confined to a habitat: a band around the bulb's
// surface, fixed at seed time and kept in bit HABITAT of every cell.

struct Params {
    // Camera axes and position in grid space; `w` unused.
    eye: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    // Target size in pixels.
    size: vec2<f32>,
    power: f32,
    glow: f32,
    hue: f32,
    // Seed: probability that a cell inside the bulb starts alive.
    density: f32,
    // Seed: habitat half-width in cells around the bulb's surface; 0 is the whole grid.
    band: u32,
    // Bit n set: a cell with n alive neighbours survives / is born.
    survive: u32,
    birth: u32,
    states: u32,
    // Seed for the hash of `density`.
    seed: u32,
    // 1 draws the cells as metaballs, 0 as blocks.
    blobs: u32,
};

// Cells per edge; the grid spans [-EXTENT, EXTENT] on every axis.
const N: i32 = 128;
const EXTENT: f32 = 1.25;
// Cell bit set where births are allowed; the low byte is the state.
const HABITAT: u32 = 0x100u;
// Cell bit set inside the seeded bulb, for the glow.
const BULB: u32 = 0x200u;
const STATE: u32 = 0xffu;

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn cell_index(c: vec3<i32>) -> i32 {
    return (c.z * N + c.y) * N + c.x;
}

fn in_grid(c: vec3<i32>) -> bool {
    return all(c >= vec3<i32>(0)) && all(c < vec3<i32>(N));
}

fn cell_center(c: vec3<i32>) -> vec3<f32> {
    return (vec3<f32>(c) + 0.5) / f32(N) * (2.0 * EXTENT) - EXTENT;
}

// Integer PCG hash (as in the playground shaders): no stripes at large inputs.
fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Orbit trap (closest approach to the origin) and whether the orbit stayed bounded.
fn bulb(p: vec3<f32>) -> vec2<f32> {
    var z = p;
    var trap = 1e5;
    let n = params.power;
    for (var i = 0; i < 8; i++) {
        let r = length(z);
        trap = min(trap, r);
        if r > 2.0 {
            return vec2<f32>(trap, 0.0);
        }
        let theta = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0)) * n;
        let phi = atan2(z.y, z.x) * n;
        z = pow(r, n) * vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)) + p;
    }
    return vec2<f32>(trap, 1.0);
}

fn inside(c: vec3<i32>) -> bool {
    return bulb(cell_center(c)).y > 0.5;
}

@compute @workgroup_size(4, 4, 4)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = vec3<i32>(id);
    if !in_grid(c) {
        return;
    }
    let here = inside(c);
    // Near the surface: the bulb's inside changes within `band` cells along some axis.
    var habitat = params.band == 0u;
    let k = i32(params.band);
    for (var axis = 0; axis < 3 && !habitat; axis++) {
        var o = vec3<i32>(0);
        o[axis] = k;
        habitat = inside(c + o) != here || inside(c - o) != here;
    }
    let roll = f32(pcg3d(vec3<u32>(id.xy, id.z ^ params.seed)).x) / 4294967295.0;
    let alive = here && habitat && roll < params.density;
    dst[cell_index(c)] = select(0u, HABITAT, habitat) | select(0u, BULB, here) | select(0u, 1u, alive);
}

@compute @workgroup_size(4, 4, 4)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = vec3<i32>(id);
    if !in_grid(c) {
        return;
    }
    // Outside the grid counts as dead.
    var count = 0u;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = c + vec3<i32>(x, y, z);
                if any(o != c) && in_grid(o) && (src[cell_index(o)] & STATE) == 1u {
                    count += 1u;
                }
            }
        }
    }
    let cell = src[cell_index(c)];
    let state = cell & STATE;
    let fixed = cell & (HABITAT | BULB);
    let bit = 1u << count;
    var next = 0u;
    if state == 0u {
        next = select(0u, 1u, (cell & HABITAT) != 0u && (params.birth & bit) != 0u);
    } else if state == 1u {
        next = select(2u, 1u, (params.survive & bit) != 0u);
    } else {
        next = state + 1u;
    }
    dst[cell_index(c)] = fixed | select(0u, next, next < params.states);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn state_at(c: vec3<i32>) -> u32 {
    if !in_grid(c) {
        return 0u;
    }
    return src[cell_index(c)] & STATE;
}

// Ray against the grid's box: entry and exit distance (entry > exit on a miss).
fn box_hit(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / rd;
    let a = (vec3<f32>(-EXTENT) - ro) * inv;
    let b = (vec3<f32>(EXTENT) - ro) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    return vec2<f32>(max(max(lo.x, lo.y), max(lo.z, 0.0)), min(min(hi.x, hi.y), hi.z));
}

// Occupied cells around the empty cell in front of face `n` of cell `c`: a cheap ambient
// occlusion term in [0.2, 1]. A flat wall fills 9 of the 27, so only more darken.
fn occlusion(c: vec3<i32>, n: vec3<i32>) -> f32 {
    var count = 0.0;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                if state_at(c + n + vec3<i32>(x, y, z)) != 0u {
                    count += 1.0;
                }
            }
        }
    }
    return 1.0 - max(count - 9.0, 0.0) / 18.0 * 0.8;
}

// Metaball kernel radius in cells and the surface threshold: a lone alive cell is a ball
// of about 0.7 cells, touching neighbours merge.
const BLOB_R2: f32 = 1.44;
const BLOB_T: f32 = 0.3;

// Metaball field at `q` (cell units) and its gradient: a (1 - r²/R²)³ kernel per cell in
// the surrounding 3×3×3, which covers the kernel's reach. Dying cells shrink as they age.
fn field(q: vec3<f32>) -> vec4<f32> {
    let base = vec3<i32>(floor(q));
    var acc = vec4<f32>(0.0);
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let cc = base + vec3<i32>(x, y, z);
                let state = state_at(cc);
                if state == 0u {
                    continue;
                }
                let d = q - (vec3<f32>(cc) + 0.5);
                let k = 1.0 - dot(d, d) / BLOB_R2;
                if k > 0.0 {
                    let w = 1.0 - f32(state - 1u) / f32(max(params.states - 1u, 1u));
                    acc += w * vec4<f32>(k * k * k, -6.0 / BLOB_R2 * k * k * d);
                }
            }
        }
    }
    return acc;
}

// The occupied cell whose kernel weighs most at `q` (cell units).
fn strongest(q: vec3<f32>) -> vec3<i32> {
    let base = vec3<i32>(floor(q));
    var best = base;
    var best_w = 0.0;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let cc = base + vec3<i32>(x, y, z);
                let state = state_at(cc);
                let d = q - (vec3<f32>(cc) + 0.5);
                let k = max(1.0 - dot(d, d) / BLOB_R2, 0.0);
                let w = (1.0 - f32(state - 1u) / f32(max(params.states - 1u, 1u))) * k * k * k;
                if state != 0u && w > best_w {
                    best = cc;
                    best_w = w;
                }
            }
        }
    }
    return best;
}

// First crossing of the metaball surface along `start + rd * s` for `s` in [s0, s1]
// (cell units), refined by bisection; -1 when none. Merged blobs can reach further than
// the look-back before `s0`: starting inside one, it bisects back towards `s_floor`.
fn march_blobs(start: vec3<f32>, rd: vec3<f32>, s0: f32, s1: f32, s_floor: f32) -> f32 {
    var prev = s0;
    if field(start + rd * s0).x > BLOB_T {
        prev = max(s0 - 2.0, s_floor);
    }
    var s = s0;
    for (var i = 0; i < 48 && s <= s1; i++) {
        if field(start + rd * s).x > BLOB_T {
            var lo = prev;
            var hi = s;
            for (var j = 0; j < 5; j++) {
                let mid = 0.5 * (lo + hi);
                if field(start + rd * mid).x > BLOB_T {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return hi;
        }
        prev = s;
        s += 0.12;
    }
    return -1.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let aspect = params.size.x / params.size.y;
    let uv = (in.uv - 0.5) * vec2<f32>(aspect, -1.0);
    let rd = normalize(params.forward.xyz * 1.8 + params.right.xyz * uv.x + params.up.xyz * uv.y);
    let ro = params.eye.xyz;

    let bg = mix(vec3<f32>(0.01, 0.0, 0.03), vec3<f32>(0.05, 0.02, 0.1), in.uv.y);
    let tint = 0.5 + 0.5 * cos(6.28318 * (params.hue + vec3<f32>(0.0, 0.33, 0.67)));
    let span = box_hit(ro, rd);
    if span.x > span.y {
        return vec4<f32>(bg, 1.0);
    }

    // Amanatides-Woo traversal in cell units.
    let scale = f32(N) / (2.0 * EXTENT);
    let start = (ro + rd * (span.x + 1e-4) + EXTENT) * scale;
    var c = clamp(vec3<i32>(floor(start)), vec3<i32>(0), vec3<i32>(N - 1));
    let dir = vec3<i32>(sign(rd));
    let delta = abs(1.0 / rd);
    var side = (sign(rd) * (vec3<f32>(c) - start) + (sign(rd) * 0.5 + 0.5)) * delta;
    var normal = vec3<i32>(0);
    // Face entered first: the axis with the latest box entry.
    let lo = min((vec3<f32>(-EXTENT) - ro) / rd, (vec3<f32>(EXTENT) - ro) / rd);
    if lo.x >= lo.y && lo.x >= lo.z {
        normal = vec3<i32>(-dir.x, 0, 0);
    } else if lo.y >= lo.z {
        normal = vec3<i32>(0, -dir.y, 0);
    } else {
        normal = vec3<i32>(0, 0, -dir.z);
    }

    var state = 0u;
    var hit = false;
    // Metaballs: ray distance (cells) where the current cell was entered, the blob surface,
    // and how far the fine march has already looked.
    var s_enter = 0.0;
    var s_hit = 0.0;
    var marched = 0.0;
    // Cells crossed inside the seeded bulb, for the glow.
    var through = 0.0;
    for (var i = 0; i < 3 * N; i++) {
        state = state_at(c);
        if in_grid(c) && (src[cell_index(c)] & BULB) != 0u {
            through += 1.0;
        }
        if !in_grid(c) {
            break;
        }
        if state != 0u {
            if params.blobs == 0u {
                hit = true;
                break;
            }
            // A ball can bulge up to a cell out of its cell: look a little back and ahead.
            // The last window's final sample can fall up to a step short of its end.
            let s_floor = max(marched - 0.2, 0.0);
            let s_from = max(max(s_enter - 1.0, marched), 0.0);
            marched = s_enter + 2.5;
            s_hit = march_blobs(start, rd, s_from, marched, s_floor);
            if s_hit >= 0.0 {
                hit = true;
                break;
            }
        }
        s_enter = min(side.x, min(side.y, side.z));
        if side.x < side.y && side.x < side.z {
            side.x += delta.x;
            c.x += dir.x;
            normal = vec3<i32>(-dir.x, 0, 0);
        } else if side.y < side.z {
            side.y += delta.y;
            c.y += dir.y;
            normal = vec3<i32>(0, -dir.y, 0);
        } else {
            side.z += delta.z;
            c.z += dir.z;
            normal = vec3<i32>(0, 0, -dir.z);
        }
    }

    // Path length through the bulb, relative to its diameter (about 7/8 of the grid).
    let glow = min(through / f32(N) * 1.15, 1.0);
    if !hit {
        return vec4<f32>(bg + tint * tint * glow * glow * params.glow, 1.0);
    }

    // Shade like the Mandelbulb: orbit-trap palette, diffuse, specular, occlusion, rim.
    var n = vec3<f32>(normal);
    var ao = 1.0;
    if params.blobs == 1u {
        // The field falls off outwards; the field a cell further out is the occlusion.
        let q = start + rd * s_hit;
        n = -normalize(field(q).yzw);
        ao = clamp(1.0 - field(q + n).x * 0.8, 0.2, 1.0);
        // Colour by the ball that dominates here, not the cell that started the march.
        c = strongest(q);
        state = state_at(c);
    } else {
        ao = occlusion(c, normal);
    }
    let trap = bulb(cell_center(c)).x;
    var base = 0.5 + 0.5 * cos(6.28318 * (params.hue + trap * 1.5 + vec3<f32>(0.0, 0.15, 0.3)));
    // Dying cells cool towards a dim ember.
    let age = f32(state - 1u) / f32(max(params.states - 1u, 1u));
    base = mix(base, vec3<f32>(0.6, 0.15, 0.05) * (1.0 - age), age);
    let light = normalize(vec3<f32>(0.6, 0.7, -0.4));
    let diffuse = max(dot(n, light), 0.0);
    let spec = pow(max(dot(reflect(rd, n), light), 0.0), 32.0) * (1.0 - age);
    let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
    let col = base * base * (0.08 + diffuse) * ao + vec3<f32>(spec * 0.6) + tint * rim * params.glow * 0.3;
    return vec4<f32>(col, 1.0);
}
