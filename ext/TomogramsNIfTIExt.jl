# Conversion between images and the volumes of NIfTI.jl. The affine of a NIfTI header places voxel
# (i, j, k), counted from 0, in the patient space RAS (see nifti1.h, the definition of NIfTI-1), in
# the unit of length of xyzt_units, usually the millimeter.
module TomogramsNIfTIExt

using Tomograms, NIfTI, LinearAlgebra

# the units of length of xyzt_units, in millimeters, and its units of time, in the order of their codes (1, 2, 3
# and 8, 16, 24)
const MILLIMETERS = (m=1000.0, mm=1.0, μm=0.001)
const TIME_UNITS = ("s", "ms", "μs")

"""
    NIVolume(img::AbstractTomogram; unit="mm", nifti2=false)

The NIfTI volume that `niwrite(path, img)` writes. To set other fields of the file, change
`vol.header` or `vol.extensions` before `niwrite(path, vol)`. `nifti2=true` gives a NIfTI-2 file,
needed for more than 32767 entries along a dimension, as in long MPI series; SimpleITK does not read
it.

* The grid dimensions come first, then the dimension `time`, then the others in their order.
  Dimensions of size 1 after the grid are left out.
* The voxel widths are the [`spacing`](@ref), or where that is 0, as for a single slice, the
  [`voxelsize`](@ref), or else 1 mm.
* A grid in [`LPS`](@ref) or [`RAS`](@ref) is placed in RAS, as patient coordinates. Of a grid in
  another space, the file keeps only the voxel widths, with a warning if that loses positions.
* The file has its lengths in millimeters; `unit` is the unit of the grid, `"mm"`, `"m"` or `"μm"`.
  A grid in a space other than LPS, RAS and [`DefaultSpace`](@ref) needs it, as for the meters of
  MPI.
* A dimension `time` keeps its first value and step if it is a [`NumericAxis`](@ref) in s, ms or μs
  with even steps, to a hundredth of a step. Else the file keeps only its frames, with a warning.
* The values keep their type, except `Bool`, written as `UInt8`, which other programs read. Many
  programs misread complex values, as of MRI reconstructions; write `abs.(img)` for them.
* Not written: the names of the dimensions, the values of other axes, the metadata, and the voxel
  size where the spacing is not 0.

Throws an `ArgumentError` for a grid with other than 3 index dimensions, without `unit` where it is
needed, and for a header or header extensions given with `img`, whose grid places the voxels.
"""
function NIfTI.NIVolume(img::AbstractTomogram; unit=nothing, nifti2=false)
  g = geometry(img)
  name = Tomograms.spacename(space(g))
  ndims(g) == 3 ||
    throw(ArgumentError("niwrite needs a grid of 3 index dimensions, got $(ndims(g)); keep a slice as img[z=k:k], " *
                        "not img[z=k], and put a 2D image on a grid of size (nx, ny, 1)"))
  isnothing(unit) && !(space(g) isa Union{LPS,RAS,DefaultSpace}) &&
    throw(ArgumentError("give the unit of the lengths of this grid in $name, which NIfTI files have in millimeters, " *
                        "such as niwrite(path, img; unit=\"m\")"))
  mm = get(MILLIMETERS, Symbol(something(unit, "mm")), nothing)
  isnothing(mm) && throw(ArgumentError("unit must be \"mm\", \"m\" or \"μm\", got $unit"))
  space(g) isa LPS && (g = transform_geometry(g, transform_between(LPS(), RAS())))
  # a single slice may have a spacing of 0, which other programs would read as 1; its thickness then is the
  # width, as in dcm2niix, and without one 1 mm
  widths = map((s, v) -> s > 0 ? mm * s : v > 0 ? mm * v : 1.0, Tuple(spacing(g)), Tuple(voxelsize(g)))
  # NIfTI's codes name patient and template coordinates only; without an affine, voxel i of the file lies at
  # widths .* (i .- 1) (method 1 of nifti1.h)
  affine = space(g) isa RAS ?
           Matrix{Float32}([Tomograms.direction(g) * Diagonal([widths...]) mm * Tomograms.origin(g)]) : nothing
  # the dimension time follows the grid, as NIfTI's dimension 4; the others keep their order
  names, grid = dims(img), Tomograms.griddims(img)
  other = filter(!in(grid), 1:ndims(img))
  other = [filter(d -> names[d] == :time, other); filter(d -> names[d] != :time, other)]
  raw = permutedims(convert(Array{eltype(img) == Bool ? UInt8 : eltype(img)}, parent(img)), (grid..., other...))
  # many programs read at most 4 or 5 dimensions, and some count those of size 1 before a larger one
  raw = reshape(raw, size(g)..., filter(!=(1), size(raw)[4:end])...)
  times = :time in names ? axis(img, :time) : 1:1
  step, start, code = timing(times)
  # NIfTI.jl writes the affine as the sform and as the matching qform; unit code 2 is the millimeter
  vol = NIVolume(raw; voxel_size=widths, orientation=affine, time_step=step, toffset=start, xyzt_units=2 + code,
                 nifti2)
  # a grid in DefaultSpace at the default origin and direction has no positions to lose
  plain = space(g) isa DefaultSpace && iszero(Tomograms.origin(g)) && isone(Tomograms.direction(g))
  isnothing(affine) && !plain &&
    @warn("NIfTI keeps only the voxel widths of this grid in $name, not its origin and direction, as it has codes " *
          "only for patient and template coordinates; to keep them, give the grid space=LPS() or space=RAS() if " *
          "its coordinates are the patient's, or map it there with transform_geometry (warned once per grid)",
          _id = g, maxlog = 1)
  # a range of integers, such as the default 1:n, only counts the frames
  iszero(vol.header.pixdim[5]) && length(times) > 1 && !(times isa AbstractRange{<:Integer}) &&
    @warn("NIfTI keeps only the frames of this image, not their times, which need a NumericAxis in s, ms or μs " *
          "with even steps (warned once per time axis)", _id = (times, Tomograms.unit(times)), maxlog = 1)
  vol
end

# the methods of NIfTI.jl for arrays, which a call with header extensions also reaches, would place the voxels
# by the header and scale the values again
NIfTI.NIVolume(::NIfTI.NIfTIHeader, ::AbstractTomogram) = refuse_header()
NIfTI.NIVolume(::NIfTI.NIfTIHeader, ::Vector{NIfTI.NIfTIExtension}, ::AbstractTomogram) = refuse_header()
refuse_header() =
  throw(ArgumentError("the grid of the image places the voxels, not a header; change the header and the extensions " *
                      "of vol = NIVolume(img) instead"))

# The step, first value and unit code of the time axis t; zeros, which leave the time fields of the header
# unset, if t is not a NumericAxis in s, ms or μs that rises in even steps, to a hundredth of a step
function timing(t)
  t isa NumericAxis{<:Real} && length(t) > 1 || return 0, 0, 0
  u = findfirst(==(string(Tomograms.unit(t))), TIME_UNITS)
  x = Float64.(t)
  step = (last(x) - first(x)) / (length(x) - 1)
  !isnothing(u) && step > 0 && all(i -> abs(first(x) + (i - 1) * step - x[i]) <= step / 100, eachindex(x)) ||
    return 0, 0, 0
  step, first(x), 8u
end

"""
    niwrite(path, img::AbstractTomogram; unit="mm", nifti2=false)

Write `img` to the NIfTI file `path`, compressed if its name ends in `.gz`: `niwrite(path,
NIVolume(img; unit, nifti2))`, see [`NIVolume`](@ref NIfTI.NIVolume(::AbstractTomogram)).
"""
NIfTI.niwrite(path::AbstractString, img::AbstractTomogram; kw...) = niwrite(path, NIVolume(img; kw...))

"""
    Tomogram(vol::NIVolume)

The image of the NIfTI volume `vol` of NIfTI.jl, for example from `niread(path)`.

* The voxels lie where `getaffine` of NIfTI.jl puts them: by the sform if its code is set, else by
  the qform, else by the voxel widths (`pixdim`, where 0 counts as 1). The grid is in millimeters,
  also for a file in meters or micrometers. It lies in [`RAS`](@ref) for patient coordinates (codes
  1 and 2), else in [`DefaultSpace`](@ref), also for template coordinates such as those of MNI 152.
* The grid dimensions are `x1`, `x2` and `x3`, also for a file with fewer dimensions. Dimension 4 is
  `time`, a [`NumericAxis`](@ref), if it has several entries and the header gives it a step and a
  unit of time; the others are `dim_4`, `dim_5` and so on.
* Values that the header scales (`scl_slope`, `scl_inter`) come scaled, in a floating-point type;
  other values as they are stored. Other fields of the header are not taken over.

A warning says if the voxel widths of the sform and of `pixdim` differ by more than 1 %, as in files
of `saveImage` from ImageUtils.jl, whose sform is the identity. To take the qform, as ITK may, set
`vol.header.sform_code = 0` before the conversion, if `vol.header.qform_code` is not 0.

Throws an `ArgumentError` for an affine with a shear, such as that of a CT with gantry tilt;
directions that are only rounded, by less than 5e-4, are made orthonormal.
"""
function Tomograms.Tomogram(vol::NIVolume)
  h = deepcopy(vol.header)
  # a width of 0, as files of one slice may have, counts as 1, as in nifti1_io.c
  h.pixdim = ntuple(k -> k in 2:4 && iszero(h.pixdim[k]) ? one(h.pixdim[k]) : h.pixdim[k], 8)
  u = Int(h.xyzt_units & 0x07)
  mm = u in 1:3 ? MILLIMETERS[u] : 1.0
  A = mm .* getaffine(h)[1:3, :]
  s, widths = [norm(A[:, k]) for k in 1:3], [mm * h.pixdim[k] for k in 2:4]
  # directions rounded to 4 decimals differ from orthonormal ones by less than 5e-4, and so do axes that are
  # 90.01 degrees apart, as in a few files
  D = A[:, 1:3] ./ s'
  isapprox(D'D, I; atol=5e-4) ||
    throw(ArgumentError("the affine of this file has a shear or a width of 0, which a grid does not have; resample " *
                        "the image first, for example with resample_to_output of nibabel"))
  all(isapprox.(s, widths; rtol=0.01)) ||
    @warn("the affine of this file gives voxel widths of $(round.(s; sigdigits=4)) mm, pixdim " *
          "$(round.(widths; sigdigits=4)) mm; the grid has those of the affine; to take pixdim and the qform, if the " *
          "file has one, set vol.header.sform_code = 0 before Tomogram(vol)")
  # niread of NIfTI.jl 0.6.4 does not skip to vox_offset: it reads the values of a .nii file right after the
  # header and its extensions, each a multiple of 16 bytes; once it skips, this check can go
  start = h.sizeof_hdr + 4 + sum(e -> cld(8 + length(e.edata), 16) * 16, vol.extensions; init=0)
  h.vox_offset > start &&
    @warn("the header puts the values at byte $(Int(h.vox_offset)) of the file, but niread of NIfTI.jl 0.6.4 reads " *
          "them from byte $start, so they may lie in the wrong voxels; save the file again with another program, " *
          "such as nibabel")
  # a slope of 0 or NaN means that the values are not scaled
  scaled = isfinite(h.scl_slope) && !iszero(h.scl_slope) && !(isone(h.scl_slope) && iszero(h.scl_inter))
  # an Array also for a big-endian file, whose bytes niread swaps lazily, in a MappedArray
  data = scaled ? collect(vol) : convert(Array, vol.raw)
  ndims(data) < 3 && (data = reshape(data, size(data, 1), size(data, 2), 1))
  code = h.sform_code > 0 ? h.sform_code : h.qform_code
  # a direction that a grid takes stays as it is, so that an image written back has the affine of its file;
  # else it becomes the nearest orthonormal one, up to terms of the order of (D'D - I)^2
  maximum(abs, D'D - I) <= 64 * eps(Float32) || (D = D * (3I - D'D) / 2)
  g = GridGeometry(size(data)[1:3]; spacing=s, origin=A[:, 4], direction=D,
                   space=code in (1, 2) ? RAS() : DefaultSpace())
  # index m + 1 of dimension 4 lies at toffset + m * pixdim[4] of nifti1.h, h.pixdim[5] here, in the time
  # unit of xyzt_units
  t = Int((h.xyzt_units & 0x38) >> 3)
  size(data, 4) > 1 && h.pixdim[5] > 0 && t in 1:3 || return Tomogram(data, g)
  time = NumericAxis(range(Float64(h.toffset); step=Float64(h.pixdim[5]), length=size(data, 4)); unit=TIME_UNITS[t])
  others = NamedTuple(Symbol(:dim_, d) => nothing for d in 5:ndims(data))
  Tomogram(data, g; axes=(x1=GridAxis(1), x2=GridAxis(2), x3=GridAxis(3), time, others...))
end

end
