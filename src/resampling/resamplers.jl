"""
    AbstractResampler

Supertype of resamplers: how [`resample`](@ref) interpolates the input at the positions of the output
voxels. A resampler implements

    resample!(r, out, img, map; fillvalue)

(see [`Tomograms.resample!`](@ref)). It may implement [`Tomograms.supports`](@ref) to refuse
inputs before the call, and [`Tomograms.resample_eltype`](@ref) if its output has another element
type than the default. The resampler is the first argument, and its type belongs to the package
that implements it, so that packages add resamplers without defining methods for types of others.
`resample!` receives the input image, so a resampler may use the [`voxelsize`](@ref) of the input,
for example to average over the thickness of a slice. A resampler that needs the target grid
implements `resample(r::MyResampler, img, target, t; fillvalue)`.
"""
abstract type AbstractResampler end

"""
    NearestResampler()

The value of the input voxel nearest to each output position. A position exactly halfway between
two voxel centers takes the voxel with the even index (Julia's `round`). Keeps the element type.
[`Tomograms.default_resampler`](@ref) picks it for integer and `Bool` element types. Reads the
input as described in [`LinearResampler`](@ref).
"""
struct NearestResampler <: AbstractResampler end

"""
    LinearResampler()

Multilinear interpolation between the `2^N` input voxels around each output position (bilinear in
2D, trilinear in 3D). Exact at voxel centers, and for images that are linear in the index between
the outermost voxel centers. In the outer half spacing, the value of the edge voxel is taken.
[`Tomograms.default_resampler`](@ref) picks it for all element types other than integers and
`Bool`; integers become `Float32`.

The resamplers of this package interpolate between the voxel centers of the input and read it up to
half a spacing beyond its outermost voxel centers; positions farther out get `fillvalue`. They do
not use the [`voxelsize`](@ref) of the input or the target: every output voxel takes the value at
its center. So they need a positive spacing along every index axis of the input;
[`Tomograms.supports`](@ref) returns `false` for an input with a spacing of 0.
"""
struct LinearResampler <: AbstractResampler end

"""
    BSplineResampler(degree)

B-spline interpolation of degree 0 to 3 with Interpolations.jl, through the voxel values (an
interpolating spline; degree 2 and 3 prefilter the input, with linear extrapolation as the boundary
condition). Runs on the CPU, for images whose data is an `Array` (not a view or a GPU array). Reads
the input as described in [`LinearResampler`](@ref). Throws an `ArgumentError` for other degrees.
"""
struct BSplineResampler <: AbstractResampler
  degree::Int
  function BSplineResampler(degree::Integer)
    0 <= degree <= 3 || throw(ArgumentError("B-spline degree must be 0 to 3, got $degree"))
    new(degree)
  end
end

"""
    resample!(r, out, img, map; fillvalue)

Writes into the array `out` the values of the image `img`, interpolated by the resampler `r`. The
method a custom [`AbstractResampler`](@ref) implements; [`resample`](@ref) allocates `out`,
computes `map` and calls it.

* `out` has the size of the output and lives on the device of `img`; its grid dimensions have the
  size of the target grid, all other dimensions that of `img`.
* For every output index, its indices in the grid dimensions, ordered as the index axes of the
  geometry (`griddims(img)[k]` is the array dimension of index axis `k`), form `j`; `map(j)` (an
  [`Tomograms.IndexMap`](@ref)) is the continuous index of the same position in the grid of `img`,
  in the same order. The indices in all other dimensions are the same in `out` and `img`.
* Positions outside the input get `fillvalue`, which `resample` always passes, converted to the
  element type of `out`.
"""
function resample! end

"""
    default_resampler(img)

The resampler [`resample`](@ref) uses without one: [`NearestResampler`](@ref) for integer and `Bool`
images, [`LinearResampler`](@ref) otherwise. It depends only on the element type; loading a package
never changes it.
"""
default_resampler(img) = eltype(img) <: Union{Integer,Bool} ? NearestResampler() : LinearResampler()

"""
    supports(r, img)

Whether the resampler `r` can resample `img`; [`resample`](@ref) throws an `ArgumentError`
otherwise. Defaults to `true`. The resamplers of this package return `false` for an input with a
spacing of 0 (see [`LinearResampler`](@ref)). [`BSplineResampler`](@ref) also returns `false` for
data that is not an `Array`. `LinearResampler` and `BSplineResampler` return `false` for an
[`AbstractSegmentation`](@ref).
"""
supports(::AbstractResampler, img) = true
supports(::Union{NearestResampler,LinearResampler}, img) = isnothing(input_grid_problem(geometry(img)))

# Why the resamplers of this package cannot read an input grid, or nothing: they read up to half a
# spacing beyond the outermost voxel centers, so they need a positive spacing.
input_grid_problem(g::GridGeometry) =
  any(iszero, spacing(g)) ? "it needs a positive spacing along every index axis, got $(Tuple(spacing(g)))" : nothing

"""
    resample([r,] img, target[, t]; fillvalue=zero(resample_eltype(r, eltype(img))))

The image `img` on the geometry `target`: every output voxel takes the value of `img` at its
position, interpolated by the resampler `r` (default: [`Tomograms.default_resampler`](@ref)`(img)`).

* `target`: a [`GridGeometry`](@ref) with as many index and world dimensions as the geometry of
  `img`.
* `t`: without a transform, `target` and the geometry of `img` must be in the same space. With an
  [`AffineTransform`](@ref), positions are mapped from the space of `target` to the space of
  `img`: `source(t)` must be the space of `target`, and `target(t)` that of `img`. Every output
  voxel pulls one value from the input.
  With an [`AbstractVaryingTransform`](@ref) such as a [`TransformSeries`](@ref), every entry of its
  dimension (for example every frame) is resampled with its own transform.
* `fillvalue`: the value of output voxels whose position the resampler cannot read in `img`; for
  the resamplers of this package, positions farther than half a spacing beyond its outermost voxel
  centers.

The other dimensions are resampled one by one, with the same positions except along the dimension
of a varying transform; the description of the
dimensions and the metadata are kept. Throws an `ArgumentError` if the spaces, the number of
dimensions or the resampler (see [`Tomograms.supports`](@ref)) do not fit, or if the image has no
non-grid dimension named `seriesdim(t)`. Throws a `DimensionMismatch` if the varying transform
and that dimension differ in length.

# Example
```julia
g = GridGeometry((64, 64); spacing=(1.0, 1.0), origin=(-31.5, -31.5))
img = Tomogram(rand(Float32, 64, 64), g)
fine = GridGeometry((128, 128); spacing=(0.5, 0.5), origin=(-31.75, -31.75))
resample(img, fine)                          # on a twice finer grid, linear interpolation
resample(NearestResampler(), img, fine; fillvalue=NaN32)
```
"""
resample(img::AbstractTomogram, target::AbstractGeometry, t=nothing; kwargs...) =
  resample(default_resampler(img), img, target, t; kwargs...)

function resample(r::AbstractResampler, img::AbstractTomogram, target::GridGeometry, t=nothing;
                  fillvalue=zero(resample_eltype(r, eltype(img))))
  supports(r, img) || throw(ArgumentError("$(nameof(typeof(r))) does not support $(summary(img))" *
                                          unsupported_hint(r, geometry(img))))
  g = geometry(img)
  (ndims(target) == ndims(g) && worlddims(target) == worlddims(g)) ||
    throw(ArgumentError("the target grid has $(ndims(target)) index and $(worlddims(target)) world dimensions, " *
                        "the grid of the image $(ndims(g)) and $(worlddims(g))"))
  if t === nothing
    checkspaces(space(target), space(g), "resample without a transform needs the image in the space of the target grid")
  else
    checkspaces(space(target), source(t), "resample needs a transform from the space of the target grid")
    checkspaces(space(g), Tomograms.target(t), "resample needs a transform into the space of the image")
  end
  Tout = resample_eltype(r, eltype(img))
  imap = index_map(target, g, t; eltype=map_eltype(eltype(img)))
  out = similar(img, Tout, target)
  resample!(r, parent(out), img, imap; fillvalue=convert(Tout, fillvalue))
  out
end

# A varying transform: every entry of its dimension of the image with its own transform.
function resample(r::AbstractResampler, img::AbstractTomogram, target::GridGeometry, t::AbstractVaryingTransform;
                  fillvalue=zero(resample_eltype(r, eltype(img))))
  D = namedaxes(img)
  name = seriesdim(t)
  d = findfirst(==(name), keys(D))
  (d === nothing || D[d] isa GridAxis) &&
    throw(ArgumentError("a transform varying along $name needs a non-grid dimension $name in the image; its " *
                        "dimensions are $(join(keys(D), ", "))"))
  size(img, d) == length(t) ||
    throw(DimensionMismatch("the transform has $(length(t)) entries, dimension $name of the image $(size(img, d))"))
  supports(r, img) || throw(ArgumentError("$(nameof(typeof(r))) does not support $(summary(img))" *
                                          unsupported_hint(r, geometry(img))))
  g = geometry(img)
  (ndims(target) == ndims(g) && worlddims(target) == worlddims(g)) ||
    throw(ArgumentError("the target grid has $(ndims(target)) index and $(worlddims(target)) world dimensions, " *
                        "the grid of the image $(ndims(g)) and $(worlddims(g))"))
  checkspaces(space(target), source(t), "resample needs a transform from the space of the target grid")
  checkspaces(space(g), Tomograms.target(t), "resample needs a transform into the space of the image")
  Tout = resample_eltype(r, eltype(img))
  out = similar(img, Tout, target)
  for k in 1:length(t)
    sel = ntuple(i -> i == d ? k : Colon(), ndims(img))
    frame = view(img, sel...)
    imap = index_map(target, g, t[k]; eltype=map_eltype(eltype(img)))
    resample!(r, view(parent(out), sel...), frame, imap; fillvalue=convert(Tout, fillvalue))
  end
  out
end

function unsupported_hint(r, g)
  problem = r isa Union{NearestResampler,LinearResampler,BSplineResampler} ? input_grid_problem(g) : nothing
  isnothing(problem) ? "" :
    ": $problem; give the input grid such a spacing, or use a resampler that uses the voxel size"
end

"""
    resample_eltype(r, T)

The element type of the output of the resampler `r` for input elements of type `T`. Interpolation
averages, so by default integers and `Bool` become `Float32` and other types stay;
[`NearestResampler`](@ref) keeps every type. A resampler that returns another type implements a
method.
"""
resample_eltype(::AbstractResampler, T) = T <: Union{Integer,Bool} ? Float32 : T
resample_eltype(::NearestResampler, T) = T

# The precision of the index map: that of the data, at least Float32 (GPUs without Float64 run the
# kernels in Float32).
map_eltype(T) = T <: Union{AbstractFloat,Complex{<:AbstractFloat}} ? promote_type(real(T), Float32) : Float32
