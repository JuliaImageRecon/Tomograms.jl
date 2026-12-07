# Tomograms.jl

Tomograms.jl stores reconstructed images together with their place in space: where each voxel lies,
the coordinate system of these positions, and what each dimension means. Reconstruction packages can
return their images as `Tomogram`s, and packages that register, segment or combine images can read
them, on the CPU or a GPU. Algorithms, file readers and viewers live in other packages.

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaImageRecon.github.io/Tomograms.jl/dev)
[![Build Status](https://github.com/JuliaImageRecon/Tomograms.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaImageRecon/Tomograms.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/JuliaImageRecon/Tomograms.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaImageRecon/Tomograms.jl)

> [!IMPORTANT]
> Tomograms.jl is at version 0.1. Its interface may change with any release.

## Features

- **Grid geometries**: an origin (the center of the first voxel), a spacing, a voxel size and a
  direction matrix for rotated and reflected grids, in a coordinate system called a space. Any
  number of dimensions; a slice keeps its place in the space of its volume.
- **Spaces as types**: a default space, the patient spaces LPS and RAS, and spaces that other
  packages define, for example for the coordinates of a scanner. Images in different spaces are
  only combined through a transform that connects them.
- **Images with named dimensions**: a `Tomogram` wraps any array with its geometry, a name for every
  dimension, values or labels for the other dimensions (time, contrast, coil, echo), and metadata.
  Operations that keep the voxels in place, such as indexing with ranges, broadcasting and
  reductions, give images again.
- **Transforms** between spaces, checked when they are composed or used.
- **Resampling** onto another grid, through a transform if the spaces differ. Nearest-neighbor and
  multilinear interpolation run in Julia's threads on the CPU and in a
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) kernel on GPUs.
  B-splines use [Interpolations.jl](https://github.com/JuliaMath/Interpolations.jl) on the CPU.
  Other packages can add resamplers.
- **Segmentations**: named segments, such as organs, on a grid; overlapping segments lie in layers.
- **Extension**: other packages add spaces, resamplers and image types by subtyping.
- Part of the [JuliaImageRecon](https://github.com/JuliaImageRecon) family.

## Example

```julia
using Tomograms

# 64 × 64 × 32 voxels of 0.5 × 0.5 × 1 mm in the patient space LPS, centered at (0, 0, 0)
g = GridGeometry((64, 64, 32); spacing=(0.5, 0.5, 1.0), center=(0, 0, 0), space=LPS())
img = Tomogram(rand(Float32, 64, 64, 32), g; dims=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))

index_to_world(g, (1, 1, 1))       # the origin: the center of the first voxel
slice = img[z=16]                  # a 64 × 64 image whose geometry is a slice in the 3D space

coarse = GridGeometry((32, 32, 16); spacing=(1.0, 1.0, 2.0), center=(0, 0, 0), space=LPS())
resample(img, coarse)              # img on the coarse grid, multilinear interpolation
```

On a GPU, wrap an array that lives on the GPU, such as a `CuArray`. Nearest-neighbor and multilinear
resampling then run on the GPU.

## Installation

Tomograms.jl is not registered. Install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaImageRecon/Tomograms.jl")
```

## Community standards

This project is part of the Julia community and follows the
[Julia community standards](https://julialang.org/community/standards/).
