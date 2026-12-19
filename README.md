# Mandelbulb Life

[![Built with game-toolkit](https://img.shields.io/badge/built%20with-game--toolkit-ffb85c)](https://game-toolkit.dev/)

The Mandelbulb from my [shader-playground](https://github.com/sunsided/shader-playground),
voxelized into a 128³ grid and handed over to a 3D cellular automaton (Game of Life with
the 26-cell Moore neighbourhood), all of it running in WGSL compute shaders and drawn by
marching the voxel grid with the playground's shading.

![The automaton churning on the bulb's surface, drawn as blocks](https://raw.githubusercontent.com/sunsided/mandelbulb-life/main/docs/images/blocks.jpg)

The first rule I tried, Amoeba, happily grew the bulb into a 128³ cube within a few
hundred generations. Running every rule on offer through a quick numpy simulation showed
that this is the norm rather than the exception: free-running 3D rules either flood the
grid, freeze, or die out. So births are confined to a *habitat*, a band a few cells wide
around the bulb's surface that is fixed when the grid is seeded. Inside it, the default
rule (Spiky growth) keeps about a quarter of the habitat alive, with roughly as many cells
changing state each generation as there are alive, and the thing stays recognizably a
Mandelbulb. Set the habitat to 0 to watch the cube happen.

Optionally, the cells are drawn as metaballs instead of blocks: each living cell adds a
smooth kernel to a field, neighbouring cells merge, and dying cells shrink as they fade.

![The same, drawn as metaballs](https://raw.githubusercontent.com/sunsided/mandelbulb-life/main/docs/images/metaballs.jpg)

## How it works

- **Seed:** a compute pass tests every cell's centre for membership in the power-n bulb
  (8 iterations, as in the playground shader), thins it out by `density` and marks the
  habitat band.
- **Step:** one compute pass per generation, ping-ponging between two storage buffers.
  Rules are "Generations" rules in `survive/birth/states` notation, e.g. `4/4/5`; cells
  beyond "alive" are dying and count down to dead.
- **Draw:** a full-screen pass walks the grid cell by cell (Amanatides-Woo). Blocks are
  shaded by face, metaballs by the field's gradient, both coloured by the bulb's orbit trap
  at the cell.

## Run

```sh
task run                        # or: cargo run --release
task run -- --blobs             # start with metaballs
task web:serve                  # browser, http://localhost:8080
```

Drag to orbit, scroll to zoom. `Space` pauses, `N` steps while paused, `R` reseeds, `M`
toggles metaballs, `H` hides the panel, `F12` saves a screenshot, `Esc` quits. Power,
density and habitat apply on the next reseed.

The automaton runs in compute shaders, so the browser version needs WebGPU; WebGL2 won't
do. `task screenshots` regenerates the images above (it opens a window for a few seconds
per image).

## License

Licensed under any of, at your option:

- [European Union Public Licence v. 1.2](https://github.com/sunsided/mandelbulb-life/blob/main/LICENSE-EUPL-1.2) (`EUPL-1.2`)
- [MIT License](https://github.com/sunsided/mandelbulb-life/blob/main/LICENSE-MIT) (`MIT`)
- [Apache License, Version 2.0](https://github.com/sunsided/mandelbulb-life/blob/main/LICENSE-APACHE-2.0) (`Apache-2.0`)

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this work by you shall be licensed as above, without any additional terms or conditions.
