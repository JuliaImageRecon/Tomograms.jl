# Conversion between images and the volumes of NIfTI.jl. The affine of a NIfTI header places voxel
# (i, j, k), counted from 0, in the patient space RAS (see nifti1.h, the definition of NIfTI-1), in
# the unit of length of xyzt_units, usually the millimeter. What the header cannot hold goes into a
# header extension: a description of the image in TOML, from which Tomogram(vol) restores it.
module TomogramsNIfTIExt

using Tomograms, NIfTI, LinearAlgebra, TOML, CRC32c

# the units of length of xyzt_units, in millimeters, and its units of time, in the order of their codes (1, 2, 3
# and 8, 16, 24)
const MILLIMETERS = (m=1000.0, mm=1.0, μm=0.001)
const TIME_UNITS = ("s", "ms", "μs")
# the code of the extension with the description: 0, "unknown private format (not recommended!)" in nifti1.h, where
# groups get a code of their own on request
const ECODE = Int32(0)

"""
    NIVolume(img::AbstractTomogram; unit="mm", nifti2=false, meta=nothing)

The NIfTI volume that `niwrite(path, img)` writes. To set other fields of the file, change
`vol.header` or `vol.extensions` before `niwrite(path, vol)`. `nifti2=true` gives a NIfTI-2 file,
needed for more than 32767 entries along a dimension, as in long MPI series; SimpleITK does not read
it.

* The grid dimensions come first, then the dimension `time`, then the others in their order.
  Dimensions of size 1 after the grid are left out.
* The voxel widths are the [`spacing`](@ref), or where that is 0, as for a single slice, the
  [`voxelsize`](@ref), or else 1 mm.
* A grid in [`LPS`](@ref) or [`RAS`](@ref) is placed in RAS, as patient coordinates. Of a grid in
  another space, the header keeps only the voxel widths, with a warning if that loses positions.
* The file has its lengths in millimeters; `unit` is the unit of the grid, `"mm"`, `"m"` or `"μm"`.
  A grid in a space other than LPS, RAS and [`DefaultSpace`](@ref) needs it, as for the meters of
  MPI.
* A dimension `time` keeps its first value and step if it is a [`NumericAxis`](@ref) in s, ms or μs
  with even steps, to a hundredth of a step. Else the header keeps only its frames, with a warning.
* The values keep their type, except `Bool`, written as `UInt8`, which other programs read. Many
  programs misread complex values, as of MRI reconstructions; write `abs.(img)` for them.
* A header extension, which other programs skip, describes the rest in TOML for
  [`Tomogram`](@ref Tomogram(::NIfTI.NIVolume)): the names and axes of the dimensions, the grid
  with its space, `Bool`, and the names, layers and values of the segments of a
  [`Segmentation`](@ref). Axis values other than integers, floating-point numbers and strings are
  left out, with a warning. The metadata of the image is not written; `meta` adds a dictionary that
  TOML holds, such as `Dict("subject" => "07")`.

Throws an `ArgumentError` for a grid with other than 3 index dimensions, without `unit` where it is
needed, for a `meta` that TOML does not hold, and for a header or header extensions given with
`img`, whose grid places the voxels.
"""
NIfTI.NIVolume(img::AbstractTomogram; unit=nothing, nifti2=false, meta=nothing) =
  volume(img, unit, nifti2, meta, nothing)

# the volume of img, whose description has the table part if it is not nothing (see niwrite)
function volume(img, unit, nifti2, meta, part)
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
  f = filegrid(g, mm)
  widths = Tuple(spacing(f))
  affine = space(f) isa RAS ?
           Matrix{Float32}([Tomograms.direction(f) * Diagonal(spacing(f)) Tomograms.origin(f)]) : nothing
  # the dimension time follows the grid, as NIfTI's dimension 4; the others keep their order
  names, grid = dims(img), Tomograms.griddims(img)
  raw = permutedims(convert(Array{eltype(img) == Bool ? UInt8 : eltype(img)}, parent(img)), fileorder(names, grid))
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
    @warn("other programs find only the voxel widths of this grid in $name, not its origin and direction, as NIfTI " *
          "has codes only for patient and template coordinates; for them to place it, give the grid space=LPS() or " *
          "space=RAS() if its coordinates are the patient's, or map it there with transform_geometry (warned once " *
          "per grid)", _id = g, maxlog = 1)
  # a range of integers, such as the default 1:n, only counts the frames
  iszero(vol.header.pixdim[5]) && length(times) > 1 && !(times isa AbstractRange{<:Integer}) &&
    @warn("other programs find only the frames of this image, not their times, which need a NumericAxis in s, ms " *
          "or μs with even steps (warned once per time axis)", _id = (times, Tomograms.unit(times)), maxlog = 1)
  d = describe(img, something(unit, "mm"), meta)
  d["values"] = stored(vol)
  isnothing(part) || (d["part"] = part)
  push!(vol.extensions, NIfTI.NIfTIExtension(ECODE, Vector{UInt8}(totoml(d))))
  vol
end

# The grid that the header of a file of the grid g, with lengths in units of mm millimeters, gives: in RAS for a grid
# in LPS or RAS; else, as NIfTI has codes only for patient and template coordinates, without codes, where voxel i of
# the file lies at widths .* (i .- 1) (method 1 of nifti1.h), in DefaultSpace
function filegrid(g, mm)
  space(g) isa LPS && (g = transform_geometry(g, transform_between(LPS(), RAS())))
  # a single slice may have a spacing of 0, which other programs would read as 1; its thickness then is the
  # width, as in dcm2niix, and without one 1 mm
  widths = map((s, v) -> s > 0 ? mm * s : v > 0 ? mm * v : 1.0, Tuple(spacing(g)), Tuple(voxelsize(g)))
  space(g) isa RAS || return GridGeometry(size(g); spacing=widths)
  GridGeometry(size(g); spacing=widths, origin=mm * Tomograms.origin(g), direction=Tomograms.direction(g), space=RAS())
end

# the order of the dimensions names of an image in its file: the grid dimensions grid, then time, then the others
function fileorder(names, grid)
  other = filter(!in(grid), 1:length(names))
  (grid..., filter(d -> names[d] == :time, other)..., filter(d -> names[d] != :time, other)...)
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

# The description of img: the names and sizes of its dimensions, its grid with lengths in the unit unit, the axes
# other than Base.OneTo, Bool, the segments without their meta, and meta, the dictionary of the user
function describe(img, unit, meta)
  g = geometry(img)
  grid = Dict("space" => Tomograms.spacename(space(g)), "unit" => string(unit), "spacing" => collect(spacing(g)),
              "voxelsize" => collect(voxelsize(g)), "origin" => collect(Tomograms.origin(g)),
              "direction" => collect.(eachcol(Tomograms.direction(g))))
  axes = Dict{String,Any}()
  for (d, n) in enumerate(dims(img))
    a = entry(axis(img, d), n)
    isnothing(a) || (axes[string(n)] = a)
  end
  d = Dict{String,Any}("tomograms_format" => 1, "dims" => collect(string.(dims(img))), "size" => collect(size(img)),
                       "grid" => grid, "axes" => axes)
  eltype(img) == Bool && (d["bool"] = true)
  img isa AbstractSegmentation &&
    (d["segments"] = [Dict("name" => s.name, "layer" => s.layer, "value" => s.value) for s in segments(img)])
  isnothing(meta) || (d["meta"] = meta)
  d
end

entry(a::GridAxis, _) = Dict("grid" => a.index)
entry(a::LayerAxis, _) = Dict("layers" => length(a))
entry(::Base.OneTo, _) = nothing
entry(a::NumericAxis, name) = entry("numeric", a, name, Tomograms.unit(a))
entry(a::CategoricalAxis, name) = entry("labels", a, name, nothing)
entry(a::AbstractVector, name) = entry("values", a, name, nothing)
function entry(key, a, name, unit)
  all(x -> x isa Union{Integer,AbstractFloat,AbstractString}, a) ||
    return @warn("the file keeps only the number of entries along $name, whose values are $(eltype(a)), not " *
                 "integers, floating-point numbers or strings (warned once per dimension and type of values)",
                 _id = (name, eltype(a)), maxlog = 1)
  e = Dict{String,Any}(key => collect(a))
  isnothing(unit) || (e["unit"] = string(unit))
  e
end

# what the description needs the stored values of vol to be: their datatype and CRC-32C, not scaled by the header
stored(vol) = scaled(vol.header) ? nothing :
  Dict("datatype" => Int(vol.header.datatype), "crc32c" => Int(crc32c(IOBuffer(reinterpret(UInt8, vec(vol.raw))))))

# a slope of 0 or NaN means that the values are not scaled
scaled(h) = isfinite(h.scl_slope) && !iszero(h.scl_slope) && !(isone(h.scl_slope) && iszero(h.scl_inter))

function totoml(d)
  try
    sprint(io -> TOML.print(io, d; sorted=true))
  catch e
    why = first(split(sprint(showerror, e), r"[,\n]"))
    throw(ArgumentError("meta must be a dictionary that TOML holds, of strings, numbers, Bools, dates, vectors and " *
                        "dictionaries, such as Dict(\"subject\" => \"07\"); here $why"))
  end
end

"""
    niwrite(path, img::AbstractTomogram; unit="mm", nifti2=false, meta=nothing, split=())

Write `img` to the NIfTI file `path`, compressed if its name ends in `.gz`: `niwrite(path,
NIVolume(img; unit, nifti2, meta))`, see [`NIVolume`](@ref NIfTI.NIVolume(::AbstractTomogram)).

`split` takes a dimension or a tuple of dimensions outside the grid, such as `:echo` or `(:echo,
:coil)`, and writes one file for each index along them, named after `path` with the indices, as
`gre_echo-2.nii.gz` (`gre_echo-02.nii.gz` for 10 to 99 echoes). Each holds that part of the image,
with these dimensions of size 1. `niwrite` then returns the paths, and
[`Tomogram(niread.(paths))`](@ref Tomogram(::AbstractVector{<:NIfTI.NIVolume})) reads the image back.
`split` throws an `ArgumentError` for a grid dimension and for a segmentation.
"""
function NIfTI.niwrite(path::AbstractString, img::AbstractTomogram; split=(), unit=nothing, nifti2=false, meta=nothing)
  names = split isa Symbol ? (split,) : Tuple(split)
  isempty(names) && return niwrite(path, volume(img, unit, nifti2, meta, nothing))
  ds = dimnum(img, names)
  img isa AbstractSegmentation && throw(ArgumentError("split takes images, not segmentations"))
  any(d -> axis(img, d) isa GridAxis, ds) &&
    throw(ArgumentError("split takes dimensions outside the grid, got $(join(names, ", "))"))
  ext = endswith(path, ".nii.gz") ? ".nii.gz" : endswith(path, ".nii") ? ".nii" : ""
  counts = map(d -> size(img, d), ds)
  # the parts of one write share an id, from the clock, so that parts of different writes are not joined
  part = Dict{String,Any}("id" => string(time_ns(); base=16), "dims" => collect(string.(names)),
                          "count" => collect(counts))
  map(vec(CartesianIndices(counts))) do I
    # the indices with leading zeros, so that the files sort in their order
    suffix = join("_$n-$(lpad(i, ndigits(c), '0'))" for (n, i, c) in zip(names, Tuple(I), counts))
    p = chopsuffix(path, ext) * suffix * ext
    sel = getindex(img; NamedTuple{names}(map(i -> i:i, Tuple(I)))...)
    niwrite(p, volume(sel, unit, nifti2, meta, merge(part, Dict("index" => collect(Tuple(I))))))
    p
  end
end

"""
    Tomogram(vol::NIVolume)

The image of the NIfTI volume `vol` of NIfTI.jl, for example from `niread(path)`.

From a file that `niwrite` wrote, it is the image that was written, as its header extension
describes it (see [`NIVolume`](@ref NIfTI.NIVolume(::AbstractTomogram))), a [`Segmentation`](@ref)
for a segmentation: the same values, dimensions, axes and grid, with lengths in its own unit, and
the `meta` written with it (a dictionary comes back as a `Dict{String,Any}`). Numbers of the axes
and the grid come back as `Int` or `Float64`, units as strings. Of spaces, Tomograms knows LPS, RAS
and [`DefaultSpace`](@ref) by name; a grid in another space comes back in DefaultSpace, with a
warning. If the values, the positions or the times in the file are no longer those that were
written, as after another program changed the file but kept the extension, or if the description
has a format version that this version of Tomograms does not read, as from a later one, a warning
says so, and the image comes from the header, as from files of other programs:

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
  img = fromheader(vol)
  d = description(vol)
  isnothing(d) ? img : something(restore(img, d, vol), img)
end

# the image of the header of vol alone (see Tomogram(vol))
function fromheader(vol)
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
  # an Array also for a big-endian file, whose bytes niread swaps lazily, in a MappedArray
  data = scaled(h) ? collect(vol) : convert(Array, vol.raw)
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

# the description in the header extensions of vol, or nothing; one of another format version, as from a later
# version of Tomograms, is left with a warning
function description(vol)
  for e in vol.extensions
    e.ecode == ECODE || continue
    d = TOML.tryparse(rstrip(String(copy(e.edata)), '\0'))
    d isa AbstractDict && haskey(d, "tomograms_format") || continue
    v = d["tomograms_format"]
    v == 1 && return d
    return @warn("the description of the image in this file has the format version $(repr(v)), which this version " *
                 "of Tomograms does not read, so the image comes from the header alone (warned once per format " *
                 "version)", _id = ("format version", v), maxlog = 1)
  end
  nothing
end

# The image of the description d in vol, or nothing, with a warning, if vol no longer has the values and the positions
# that were written, as when another program changed the file and kept the extension; img0 is the image of the header.
# Format 1 fixes how niwrite fills the header (timing, filegrid, fileorder), which this checks: a change to those needs
# a new format version, with these rules kept for files of format 1.
function restore(img0, d, vol)
  names, sz, gd = Tuple(Symbol.(d["dims"])), Tuple(d["size"]), d["grid"]
  entries = map(n -> get(d["axes"], string(n), nothing), names)
  grid = ntuple(k -> findfirst(e -> !isnothing(e) && get(e, "grid", 0) == k, entries), 3)
  known = gd["space"] == "LPS" ? LPS() : gd["space"] == "RAS" ? RAS() : DefaultSpace()
  g = GridGeometry(map(k -> sz[k], grid); spacing=gd["spacing"], voxelsize=gd["voxelsize"], origin=gd["origin"],
                   direction=reduce(hcat, gd["direction"]), space=known)
  axes = NamedTuple{names}(map(axisof, entries))
  # the times in the header, as niwrite writes them for the axis time (nothing for Base.OneTo gives no times)
  step, start, code = timing(:time in names ? axes.time : nothing)
  h = vol.header
  stored(vol) == d["values"] && length(img0) == prod(sz) &&
    (h.pixdim[5], h.toffset, h.xyzt_units) == (oftype(h.pixdim[5], step), oftype(h.toffset, start), 2 + code) &&
    isapprox(geometry(img0), filegrid(g, MILLIMETERS[Symbol(gd["unit"])])) ||
    return @warn("the values, the positions or the times in this file are no longer those that niwrite of Tomograms " *
                 "wrote, so the image comes from the header alone, without the description in its header extension")
  known == DefaultSpace() && gd["space"] != "DefaultSpace" &&
    @warn("the grid of this file lies in $(gd["space"]), a space that Tomograms does not know by name; it comes back " *
          "in DefaultSpace (warned once per space)", _id = gd["space"], maxlog = 1)
  order = fileorder(names, grid)
  data = reshape(parent(img0), map(k -> sz[k], order))
  issorted(order) || (data = permutedims(data, invperm(collect(order))))
  get(d, "bool", false) && (data = map(!iszero, data))
  img = Tomogram(data, g; axes, meta=get(d, "meta", NamedTuple()))
  haskey(d, "segments") || return img
  Segmentation(img, Segment[Segment(s["name"], s["layer"], s["value"]) for s in d["segments"]])
end

# the axis of an entry of the description; nothing, which Tomogram fills with Base.OneTo, without one
axisof(::Nothing) = nothing
function axisof(e)
  haskey(e, "grid") && return GridAxis(e["grid"])
  haskey(e, "layers") && return LayerAxis(e["layers"])
  haskey(e, "numeric") && return NumericAxis(e["numeric"]; unit=get(e, "unit", nothing))
  haskey(e, "labels") ? CategoricalAxis(e["labels"]) : e["values"]
end

"""
    Tomogram(vols::AbstractVector{<:NIVolume})

The image that `niwrite(path, img; split)` wrote into the files of the volumes `vols`, given in any
order, as in `Tomogram(niread.(paths))`. Throws an `ArgumentError` unless `vols` are all the parts
of one such image, each once and unchanged.
"""
function Tomograms.Tomogram(vols::AbstractVector{<:NIVolume})
  isempty(vols) && throw(ArgumentError("got no files"))
  parts = map(enumerate(vols)) do (k, vol)
    d = description(vol)
    img = isnothing(d) || !haskey(d, "part") ? nothing : restore(fromheader(vol), d, vol)
    isnothing(img) &&
      throw(ArgumentError("file $k of $(length(vols)) is not an unchanged part of an image that niwrite split"))
    img, d["part"]
  end
  img1, info = first(parts)
  all(x -> last(x)["id"] == info["id"], parts) || throw(ArgumentError("the files are parts of different images"))
  counts = Tuple(info["count"])
  sort([Tuple(p["index"]) for (_, p) in parts]) == sort(vec(Tuple.(CartesianIndices(counts)))) ||
    throw(ArgumentError("the files are not the $(prod(counts)) parts of the image, each once"))
  # the position of each dimension among the split dimensions, or nothing
  j = ntuple(k -> findfirst(==(k), dimnum(img1, Tuple(Symbol.(info["dims"])))), ndims(img1))
  data = similar(parent(img1), ntuple(k -> isnothing(j[k]) ? size(img1, k) : counts[j[k]], ndims(img1)))
  for (img, p) in parts
    data[ntuple(k -> isnothing(j[k]) ? Colon() : p["index"][j[k]]:p["index"][j[k]], ndims(img1))...] = parent(img)
  end
  # along a split dimension, the axis of a part at each index
  axes = ntuple(ndims(img1)) do k
    isnothing(j[k]) && return axis(img1, k)
    joinaxes([axis(first(img for (img, p) in parts if p["index"][j[k]] == i), k) for i in 1:counts[j[k]]])
  end
  Tomogram(data, geometry(img1); axes=NamedTuple{dims(img1)}(axes), meta=meta(img1))
end

# One axis from the axes of length 1 of the parts, in their order; the integers 1 to n, as from Base.OneTo(n), and axes
# whose values the files left out give Base.OneTo(n)
function joinaxes(as)
  v = reduce(vcat, collect.(as))
  a = first(as)
  a isa NumericAxis && return NumericAxis(v; unit=Tomograms.unit(a))
  a isa CategoricalAxis && return CategoricalAxis(v)
  a isa Base.OneTo || eltype(v) <: Integer && v == 1:length(v) ? Base.OneTo(length(v)) : v
end

end
