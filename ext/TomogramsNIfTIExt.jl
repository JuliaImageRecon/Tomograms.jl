# Conversion between images and the volumes of NIfTI.jl. The sform of a NIfTI header places voxel
# (i, j, k), counted from 0, in the patient space RAS (see the header nifti1.h of the NIfTI-1 format).
module TomogramsNIfTIExt

using Tomograms, NIfTI, LinearAlgebra

"""
    NIVolume(img::AbstractTomogram)

The NIfTI volume of `img`, for `niwrite` of NIfTI.jl. The sform places the voxels in RAS, with the
spacing as voxel widths, in millimeters. The grid dimensions come first, in the order of the index
axes, the others follow in their order. The values are copied to an `Array`, in the element type of
`img`. Not written: a voxel size other than the spacing, the names and values of the dimensions,
the metadata, and the segments of a [`Segmentation`](@ref), only its labels.

Throws an `ArgumentError` for a grid with other than 3 index dimensions (keep the axis of a slice
with a range, as in `img[z=k:k]`), in a space other than [`LPS`](@ref) and [`RAS`](@ref), or with a
spacing of 0, for more than 7 dimensions, and for `Bool` values, which nibabel and ITK do not read
(write `UInt8.(img)`).
"""
function NIfTI.NIVolume(img::AbstractTomogram)
  g = geometry(img)
  ndims(g) == 3 ||
    throw(ArgumentError("NIfTI needs a grid of 3 index dimensions, got $(ndims(g)); keep a sliced axis as in img[z=k:k]"))
  space(g) isa Union{LPS,RAS} ||
    throw(ArgumentError("NIfTI needs a grid in LPS or RAS, got $(space(g)); see transform_geometry"))
  all(>(0), spacing(g)) || throw(ArgumentError("NIfTI needs a positive spacing, got $(Tuple(spacing(g)))"))
  ndims(img) <= 7 || throw(ArgumentError("NIfTI files have at most 7 dimensions, got $(ndims(img))"))
  eltype(img) == Bool && throw(ArgumentError("nibabel and ITK do not read NIfTI files of Bool; write UInt8.(img)"))
  space(g) isa LPS && (g = transform_geometry(g, transform_between(LPS(), RAS())))
  sform = [Tomograms.direction(g) * Diagonal(spacing(g)) Tomograms.origin(g)]
  grid = Tomograms.griddims(img)
  raw = permutedims(convert(Array, parent(img)), (grid..., filter(!in(grid), 1:ndims(img))...))
  vol = NIVolume(raw; voxel_size=Tuple(spacing(g)), orientation=Matrix{Float32}(sform))
  # NIfTI.jl 0.6.3 sets the code of the qform without the qform (NIfTI.jl#26); readers use the sform
  vol.header.qform_code = 0
  vol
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
millimeters, in [`RAS`](@ref) for scanner or aligned coordinates (codes 1 and 2), else in
[`DefaultSpace`](@ref): template coordinates, such as those of MNI 152, are not the patient's.
NIfTI's dimensions 1 to 3 are the grid, also in a file with fewer dimensions. Values that the slope
and intercept of the header scale are those of `getindex` of NIfTI.jl, in a floating-point type;
other values are kept as stored.

Throws an `ArgumentError` for an sform with a shear, which a grid does not have; for a file with a
qform, `vol.header.sform_code = 0` selects the qform instead.
"""
function Tomograms.Tomogram(vol::NIVolume)
  h = vol.header
  A = millimeters(h.xyzt_units & 0x07) .* getaffine(h)[1:3, :]
  s = [norm(A[:, k]) for k in 1:3]
  scaled = !iszero(h.scl_slope) && !(isone(h.scl_slope) && iszero(h.scl_inter))
  # niread swaps the bytes of a big-endian file lazily, in an array that resample does not take
  data = scaled ? collect(vol) : convert(Array, vol.raw)
  ndims(data) < 3 && (data = reshape(data, (size(data)..., ntuple(_ -> 1, 3 - ndims(data))...)))
  code = h.sform_code > 0 ? h.sform_code : h.qform_code
  g = GridGeometry(size(data)[1:3]; spacing=s, origin=A[:, 4], direction=A[:, 1:3] ./ s',
                   space=code in (1, 2) ? RAS() : DefaultSpace())
  Tomogram(data, g)
end

# millimeters per spatial unit of the header: 1 meter, 2 millimeter, 3 micrometer, 0 unknown
millimeters(code) = code == 1 ? 1000.0 : code == 3 ? 0.001 : 1.0

end
