# # Write a Resampler
#
# [`resample`](@ref) takes the resampler as its first argument. A resampler is a type of its own, so
# a package adds one by defining a type and a method for it, without changing Tomograms. This guide
# writes a resampler for masks that keeps thin structures, which nearest-neighbor resampling can
# lose on a coarser grid. [Grids, Spaces and Transforms](@ref) explains how resampling works.

using Tomograms, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## The problem
#
# A mask of a vessel one pixel wide (a pixel is a 2D voxel), on a grid of 1 mm:

g = GridGeometry((32, 32); spacing=(1.0, 1.0), origin=(0.0, 0.0))
vessel = Tomogram([i == 15 for i in 1:32, j in 1:32], g);

# On a grid of 2 mm, the center of every coarse pixel lies halfway between two columns of fine
# pixels. [`NearestResampler`](@ref) reads one of them; here, with positions exactly halfway, it
# rounds to the even index and never reads the column of the vessel: the coarse mask is empty.

coarse = GridGeometry((16, 16); spacing=(2.0, 2.0), origin=(0.5, 0.5))
nearest = resample(NearestResampler(), vessel, coarse)
count(parent(nearest))

# The figure shows why. The vessel (white) is the fine column at `x = 14` mm, from 13.5 to 14.5 mm.
# The coarse pixels have gray edges and orange centers. The vessel lies at the left edge of the
# coarse pixel centered at `x = 14.5` mm. Nearest-neighbor resampling reads the fine column at
# `x = 15` there. For the pixel at `x = 12.5` mm it reads `x = 13`. Both columns miss the vessel:

fig = Figure(size=(820, 400)) #hide
lim = ((-0.5, 31.5), (-0.5, 31.5)) #hide
ax = world_axis(fig, (1, 1); title="fine mask, coarse pixels and their centers", limits=lim) #hide
world_image!(ax, vessel; colorrange=(0, 1)) #hide
vlines!(ax, -0.5:2:31.5; color=:gray60, linewidth=0.8) #hide
hlines!(ax, -0.5:2:31.5; color=:gray60, linewidth=0.8) #hide
scatter!(ax, vec([Point2f(index_to_world(coarse, (i, j))) for i in 1:16, j in 1:16]); #hide
         color=:darkorange, markersize=6) #hide
ax = world_axis(fig, (1, 2); title="NearestResampler, 2 mm", limits=lim) #hide
world_image!(ax, nearest; colorrange=(0, 1)) #hide
save("resampler_problem.png", fig) #hide
nothing #hide
# ![The fine vessel mask with the coarse pixels and their centers, and the empty result](resampler_problem.png)

# ## The resampler
#
# `AnyNeighbor` marks an output pixel if any input pixel around its position is marked. A resampler
# implements [`Tomograms.resample!`](@ref). It fills the output array `out`. For an output index
# `j`, `imap(j)` is the fractional input index at the same position. Both use the order of the
# geometry's index axes; this resampler also requires that order for the array dimensions.
# Positions more than half a spacing outside the input get the keyword `fillvalue`, which
# `resample` always passes. In the outer half spacing, the edge value is used, as in the resamplers
# of this package.
#
# [`Tomograms.supports`](@ref) states which images it takes: `Bool` data in an `Array`, only grid
# dimensions, in the order of the index axes. [`Tomograms.resample_eltype`](@ref) states that it
# returns `Bool`:

struct AnyNeighbor <: AbstractResampler end

function Tomograms.supports(::AnyNeighbor, img)
  eltype(img) == Bool && parent(img) isa Array && Tomograms.griddims(img) == ntuple(identity, ndims(img))
end
Tomograms.resample_eltype(::AnyNeighbor, ::Type) = Bool

function Tomograms.resample!(::AnyNeighbor, out, img, imap; fillvalue)
  data = parent(img)
  n = size(data)
  for j in CartesianIndices(out)
    p = imap(Tuple(j))
    if all(k -> 0.5 <= p[k] <= n[k] + 0.5, eachindex(p))
      lo = ntuple(k -> clamp(floor(Int, p[k]), 1, n[k]), length(n))
      hi = ntuple(k -> clamp(floor(Int, p[k]) + 1, 1, n[k]), length(n))
      out[j] = any(data[CartesianIndex(lo):CartesianIndex(hi)])
    else
      out[j] = fillvalue
    end
  end
  out
end

# The same call as with the built-in resamplers; every coarse pixel along the vessel is marked:

mask = resample(AnyNeighbor(), vessel, coarse)
count(parent(mask)), eltype(mask)

#-

fig = Figure(size=(420, 400)) #hide
ax = world_axis(fig, (1, 1); title="AnyNeighbor, 2 mm, with the fine vessel", limits=lim) #hide
world_image!(ax, mask; colorrange=(0, 1)) #hide
mask_outline!(ax, vessel; color=:darkorange, linewidth=2) #hide
save("resampler_result.png", fig) #hide
nothing #hide
# ![The vessel resampled to 2 mm with AnyNeighbor, and the outline of the fine vessel](resampler_result.png)

# The marked coarse pixels form one column, 2 mm wide, which contains the vessel (orange outline).
#
# For an image it does not support, `resample` refuses before the call:

try #hide
resample(AnyNeighbor(), Tomogram(rand(32, 32), g), coarse)
catch e #hide
  print(sprint(showerror, e)) #hide
end #hide

# ## Limits
#
# `AnyNeighbor` reads the 2 × 2 input voxels around a position (2 × 2 × 2 in 3D). On this grid, twice
# as coarse with its centers halfway between input centers, that covers each output voxel. With
# other offsets or coarser grids it misses input voxels, and thin structures get lost again. At a
# voxel center it reads that voxel and its neighbors in the positive directions, so a mask grows by
# one voxel to that side.
#
# For coarser grids, a resampler reads every input voxel inside the output voxel. The columns of
# `imap.M` give the step between neighboring output voxels, in input voxels. The index map contains
# the two geometries and the transform, so a resampler never handles spaces or directions.
#
# For a GPU, the loop becomes a KernelAbstractions kernel on `KernelAbstractions.get_backend(out)`.
# The map is `isbits`, so it is passed as a kernel argument (see [`Tomograms.IndexMap`](@ref)). Its
# element type is that of the data, at least `Float32`. The kernel in
# `ext/TomogramsKernelAbstractionsExt.jl` and the functions it calls in `src/resampling/kernels.jl`
# are a model.
