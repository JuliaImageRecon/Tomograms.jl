# Conversion between images and the volumes of NIfTI.jl. The sform of a NIfTI header places voxel
# (i, j, k), counted from 0, in the patient space RAS (see the header nifti1.h of the NIfTI-1 format).
module TomogramsNIfTIExt

using Tomograms, NIfTI, LinearAlgebra

"""
    NIVolume(img::AbstractTomogram)

The NIfTI volume of `img`, for `niwrite` of NIfTI.jl. The grid dimensions come first, in the order
of the index axes, then the dimension `time` as NIfTI's time axis, then the others in their order.
The spacing gives the voxel widths; lengths are written unchanged, as millimeters. For a grid in
[`LPS`](@ref) or [`RAS`](@ref), the sform places the voxels in RAS. A grid in another space keeps
only its voxel widths and reads back in [`DefaultSpace`](@ref) with the default origin and
direction; unless it is such a grid already, a warning says so, once per type of space in a session.
If `time` is a [`NumericAxis`](@ref) in s, ms or μs whose values rise in even steps, the header
holds its first value, step and unit, provided that the header's 32-bit numbers give back each
value to a hundredth of a step. The values are copied to an `Array`, in the element type of `img`.
Not written: a voxel size other than the spacing, the names and the other values of the dimensions,
the metadata, and the segments of a [`Segmentation`](@ref), only its labels.

Throws an `ArgumentError` for a grid with other than 3 index dimensions (keep the axis of a slice
with a range, as in `img[z=k:k]`) or with a spacing of 0, for more than 7 dimensions, and for `Bool`
values, which nibabel and ITK do not read (write `UInt8.(img)`).
"""
function NIfTI.NIVolume(img::AbstractTomogram)
  g = geometry(img)
  ndims(g) == 3 ||
    throw(ArgumentError("NIfTI needs a grid of 3 index dimensions, got $(ndims(g)); for a slice, keep its axis as in img[z=k:k]"))
  all(>(0), spacing(g)) || throw(ArgumentError("NIfTI needs a positive spacing, got $(Tuple(spacing(g)))"))
  ndims(img) <= 7 || throw(ArgumentError("NIfTI files have at most 7 dimensions, got $(ndims(img))"))
  eltype(img) == Bool && throw(ArgumentError("nibabel and ITK do not read NIfTI files of Bool; write UInt8.(img)"))
  space(g) isa LPS && (g = transform_geometry(g, transform_between(LPS(), RAS())))
  # NIfTI's codes name patient and template spaces only; without an sform, readers place voxel i at
  # spacing .* (i .- 1) (method 1 of nifti1.h)
  sform = space(g) isa RAS ? Matrix{Float32}([Tomograms.direction(g) * Diagonal(spacing(g)) Tomograms.origin(g)]) :
          nothing
  D, grid = Tomograms.dims(img), Tomograms.griddims(img)
  # the dimension time follows the grid, as NIfTI's dimension 4; the others keep their order
  other = filter(!in(grid), 1:ndims(img))
  other = [filter(d -> keys(D)[d] == :time, other); filter(d -> keys(D)[d] != :time, other)]
  raw = permutedims(convert(Array, parent(img)), (grid..., other...))
  step, start, code = timing(get(D, :time, nothing))
  vol = NIVolume(raw; voxel_size=Tuple(spacing(g)), orientation=sform, time_step=step, toffset=start,
                 xyzt_units=2 + code)
  # with an sform, NIfTI.jl 0.6.3 also sets the qform code to 1, for a qform that does not match it
  # (NIfTI.jl#26); with code 0, readers use the sform
  vol.header.qform_code = 0
  # only a grid in DefaultSpace with the default origin and direction reads back the same
  plain = space(g) isa DefaultSpace && iszero(Tomograms.origin(g)) && isone(Tomograms.direction(g))
  isnothing(sform) && !plain &&
    @warn("NIfTI keeps only the spacing of this grid in $(Tomograms.spacename(space(g))), not the positions of its " *
          "voxels; to keep patient coordinates, build the grid in their space, space=LPS() as in DICOM or " *
          "space=RAS() as in NIfTI", _id = typeof(space(g)), maxlog = 1)
  vol
end

# NIfTI's time axis: a NumericAxis in the units of the codes 8, 16 and 24 of xyzt_units
const TIME_UNITS = ("s", "ms", "μs")

# The step, first value and unit code that the header holds for the time axis t: zeros, which leave
# its time fields unset, unless t is in these units and rises in even steps that the header's Float32
# numbers give back to a hundredth of a step
function timing(t)
  t isa NumericAxis{<:Real} && string(Tomograms.unit(t)) in TIME_UNITS && length(t) > 1 || return 0, 0, 0
  start, step = Float32(first(t)), Float32((last(t) - first(t)) / (length(t) - 1))
  0 < step < Inf && all(i -> abs(start + (i - 1) * Float64(step) - t[i]) <= step / 100, eachindex(t)) ||
    return 0, 0, 0
  step, start, 8 * findfirst(==(string(Tomograms.unit(t))), TIME_UNITS)
end

"""
    niwrite(path, img::AbstractTomogram)

Write `img` to the NIfTI file `path`: `niwrite(path, NIVolume(img))`, see
[`NIVolume`](@ref NIfTI.NIVolume(::AbstractTomogram)).
"""
NIfTI.niwrite(path::AbstractString, img::AbstractTomogram) = niwrite(path, NIVolume(img))

"""
    Tomogram(vol::NIVolume)

The image of the NIfTI volume `vol` of NIfTI.jl, for example from `niread(path)`. Its grid has the
positions of `getaffine` of NIfTI.jl (the sform, else the qform, else the voxel widths), in
millimeters. They are in [`RAS`](@ref) for patient coordinates (codes 1 and 2), else in
[`DefaultSpace`](@ref): template coordinates, such as those of MNI 152, are not the patient's.
NIfTI's dimensions 1 to 3 are the grid, also in a file with fewer dimensions. Dimension 4, if it
has more than one entry and the header gives it a positive step and a unit of time (s, ms or μs),
is the axis `time`: a [`NumericAxis`](@ref) from `toffset` in these steps. Values that the header
scales (`scl_slope`, `scl_inter`) come scaled, as from `getindex` of NIfTI.jl, in a floating-point
type; other values are kept as stored.

Throws an `ArgumentError` for an sform with a shear, which a grid does not have; for a file with a
qform, `vol.header.sform_code = 0` selects the qform instead.
"""
function Tomograms.Tomogram(vol::NIVolume)
  h = vol.header
  A = millimeters(h.xyzt_units & 0x07) .* getaffine(h)[1:3, :]
  s = [norm(A[:, k]) for k in 1:3]
  scaled = !iszero(h.scl_slope) && !(isone(h.scl_slope) && iszero(h.scl_inter))
  # niread swaps the bytes of a big-endian file lazily, in a MappedArray; BSplineResampler needs an Array
  data = scaled ? collect(vol) : convert(Array, vol.raw)
  ndims(data) < 3 && (data = reshape(data, (size(data)..., ntuple(_ -> 1, 3 - ndims(data))...)))
  code = h.sform_code > 0 ? h.sform_code : h.qform_code
  g = GridGeometry(size(data)[1:3]; spacing=s, origin=A[:, 4], direction=A[:, 1:3] ./ s',
                   space=code in (1, 2) ? RAS() : DefaultSpace())
  # index m + 1 of dimension 4 lies at toffset + m * pixdim[4] of nifti1.h, h.pixdim[5] here, in the
  # time unit of xyzt_units
  u = (h.xyzt_units & 0x38) >> 3
  time = ndims(data) >= 4 && size(data, 4) > 1 && h.pixdim[5] > 0 && u in 1:3 ?
         NumericAxis(range(Float64(h.toffset); step=Float64(h.pixdim[5]), length=size(data, 4)); unit=TIME_UNITS[u]) :
         nothing
  names = ntuple(d -> d <= 3 ? Symbol(:x, d) : d == 4 && time !== nothing ? :time : Symbol(:dim_, d), ndims(data))
  Tomogram(data, g; dims=NamedTuple{names}(ntuple(d -> d <= 3 ? GridAxis(d) : d == 4 ? time : nothing, ndims(data))))
end

# millimeters per spatial unit of the header: 1 meter, 2 millimeter, 3 micrometer, 0 unknown
millimeters(code) = code == 1 ? 1000.0 : code == 3 ? 0.001 : 1.0

end
