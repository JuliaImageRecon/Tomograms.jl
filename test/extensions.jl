@testitem "ImageGeoms: conversion" tags = [:extensions] begin
  using ImageGeoms
  # positions agree voxel by voxel, with an offset, a negative spacing and a 3D grid
  ig = ImageGeom((16, 12, 5), (0.5, -0.25, 2.0), (0.5, -1.0, 0.0))
  g = GridGeometry(ig; space=LPS())
  @test space(g) == LPS()
  for (i, j, k) in ((1, 1, 1), (16, 12, 5), (3, 7, 2))
    @test index_to_world(g, (i, j, k)) == [ImageGeoms.axis(ig, 1)[i], ImageGeoms.axis(ig, 2)[j], ImageGeoms.axis(ig, 3)[k]]
  end
  # the negative spacing is a flipped direction column, the spacing stays positive
  @test spacing(g) == [0.5, 0.25, 2.0]
  @test Tomograms.direction(g)[:, 2] == [0.0, -1.0, 0.0]
  # back to an ImageGeom: the same voxel positions (offsets are stored in Float32)
  ig2 = ImageGeom(g)
  @test ig2.dims == ig.dims && ig2.deltas == ig.deltas && ig2.offsets == ig.offsets
  # rotated grids have no ImageGeom
  @test_throws ArgumentError ImageGeom(GridGeometry((4, 4); direction=[0 -1; 1 0]))
  # grids from an ImageGeom have voxels as large as the spacing, also along a flipped axis
  @test voxelsize(g) == spacing(g) && all(>(0), voxelsize(g))
  # an ImageGeom needs a positive spacing; it has no voxel size, so that of the grid is not kept
  @test_throws ArgumentError ImageGeom(GridGeometry((4, 1); spacing=(1.0, 0.0)))
  @test ImageGeom(GridGeometry((4, 1); voxelsize=(1.0, 2.0))).deltas == (1.0, 1.0)
  @test ImageGeom(GridGeometry((4, 4); voxelsize=(1.0, 2.0))).deltas == (1.0, 1.0)
  # the support mask as a Bool image on the same grid
  m = Tomograms.support_mask(ImageGeom((8, 8), (1.0, 1.0), (0.0, 0.0), circle(ImageGeom((8, 8), (1.0, 1.0)))))
  @test eltype(m) == Bool && size(m) == (8, 8) && count(parent(m)) < 64
end

@testitem "ImageGeoms: element type" tags = [:extensions] begin
  using ImageGeoms
  # the voxel sizes decide; the offsets of an ImageGeom are always Float32 and do not lower a Float64
  for T in (Float32, Float64)
    ig = ImageGeom((8, 6), T.((0.5, -0.25)), (0.5, -1.0))
    g = GridGeometry(ig)
    @test eltype(g) == T
    @test index_to_world(g, (8, 6)) ≈ [ImageGeoms.axis(ig, 1)[8], ImageGeoms.axis(ig, 2)[6]] rtol = 4eps(T)
  end
end

@testitem "ImageGeoms: units" tags = [:extensions] begin
  using ImageGeoms, Unitful
  # spacings and positions with a unit become plain numbers in that unit
  ig = ImageGeom((4, 4), (2.0u"mm", 2.0u"mm"), (0.0, 0.0))
  g = GridGeometry(ig)
  @test spacing(g) == [2.0, 2.0] && Tomograms.origin(g) == [-3.0, -3.0]
end

@testitem "ImagePhantoms: phantoms on grids" tags = [:extensions] begin
  using ImagePhantoms
  objects = [circle((1.0, -2.0), 5.0, 1.0), rect((-6.0, 3.0), (4.0, 8.0), 0.0, 0.5)]
  f = phantom(objects)
  # on any grid, also a rotated one, every voxel takes the value at its center
  c, s = cosd(30), sind(30)
  for g in (GridGeometry((32, 24); spacing=(0.5, 0.75), origin=(-8.0, -9.0)),
            GridGeometry((30, 30); spacing=(0.5, 0.5), origin=(-7.25, 7.0), direction=[c s; s -c]))
    img = phantom(g, objects)
    # Float64 object values give a Float64 image (the element type is at least Float32)
    @test img isa Tomogram && geometry(img) === g && eltype(img) == Float64
    @test parent(img) == [f(index_to_world(g, (i, j))...) for i in 1:size(g, 1), j in 1:size(g, 2)]
  end
  # oversampling averages over subpoints of the voxel: a voxel cut in half by the edge of a rect
  # whose edge runs along an index axis gets the mean of both sides
  g = GridGeometry((4, 1); spacing=(1.0, 1.0), origin=(-1.5, 0.0))
  half = phantom(g, [rect((-1.5, 0.0), (2.0, 10.0), 0.0, 1.0)]; oversample=4)
  @test parent(half)[:, 1] == [1, 0.5, 0, 0]
  @test eltype(phantom(g, [circle(1.0f0, 1.0f0)])) == Float32
  # objects must match the dimensions of the space
  @test_throws ArgumentError phantom(GridGeometry((4, 4, 4)), objects)
  # oversampling spreads the points over the voxel size, not the spacing: a slab |z| < 1/2 covers a
  # quarter of voxels 4 thick, and 2 of their 8 points along z (none on its edges)
  slab = [cuboid((0, 0, 0), (100, 100, 1), (0, 0, 0), 1.0)]
  thick = GridGeometry((1, 1, 2); spacing=(1.0, 1.0, 1.0), voxelsize=(1.0, 1.0, 4.0))
  @test parent(phantom(thick, slab; oversample=8))[:] == [0.25, 0.25]
  single = GridGeometry((1, 1, 1); spacing=(1.0, 1.0, 0.0), voxelsize=(1.0, 1.0, 4.0))
  @test parent(phantom(single, slab; oversample=8))[1] == 0.25
  # without oversampling the value at the center; with voxel size 0 no spread along that axis
  @test parent(phantom(single, slab))[1] == 1
  @test parent(phantom(GridGeometry((1, 1, 1); spacing=(1.0, 1.0, 0.0)), slab; oversample=8))[1] == 1
end

@testitem "NIfTI: export" tags = [:extensions, :gpu] setup = [Device] begin
  using NIfTI
  # a grid in LPS, turned by 90 degrees about z, with z flipped; the echoes come before the grid
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), origin=(10.0, -20.0, 30.0),
                   direction=[0 -1 0; 1 0 0; 0 0 -1], space=LPS())
  data = reshape(Float32.(1:48), 2, 4, 3, 2)
  img = Tomogram(data, g; axes=(echo=NumericAxis([5.0, 10.0]; unit="ms"), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
  vol = NIVolume(img)
  h = vol.header
  # the grid dimensions first, in the order of the index axes, whatever the order of the array
  @test vol.raw == permutedims(data, (2, 3, 4, 1))
  permuted = NIVolume(permutedims(img, (4, 2, 1, 3)))
  @test permuted.raw == vol.raw && getaffine(permuted) == getaffine(vol)
  # voxel (2, 3, 1) lies at (10, -20, 30) + direction * (0.5, 4, 0) = (6, -19.5, 30) in LPS; NIfTI
  # counts it from 0, as (1, 2, 0), in RAS, where x and y change sign
  @test getaffine(h) * [1, 2, 0, 1] == [-6.0, 19.5, 30.0, 1.0]
  # the affine as sform and as qform
  @test (h.sform_code, h.qform_code) == (1, 1)
  # echo times are not NIfTI's time: dimension 4 has no step and no unit of time (2 is mm)
  @test (h.toffset, h.pixdim[5], h.xyzt_units) == (0, 0, 2)
  # a segmentation is written as its labels, a mask of Bool as UInt8
  labels = Segmentation(Tomogram(rand(UInt8, 4, 3, 2), g), Segment[])
  @test NIVolume(labels).raw == parent(labels) && getaffine(NIVolume(labels)) == getaffine(vol)
  mask = Tomogram(rand(Bool, 4, 3, 2), g)
  @test NIVolume(mask).raw == parent(mask) && eltype(NIVolume(mask).raw) == UInt8
  # data on a GPU is copied to the CPU, without scalar indexing
  allowscalar(false)
  @test NIVolume(adapt(DeviceArray, img)).raw == vol.raw
  allowscalar(true)
  # more entries along a dimension than the 16 bits of NIfTI-1 hold, as in 12 minutes of MPI frames, need
  # a NIfTI-2 file
  long = Tomogram(zeros(UInt8, 1, 1, 1, 32768), GridGeometry((1, 1, 1); space=LPS()))
  path = joinpath(mktempdir(), "long.nii")
  niwrite(path, long; nifti2=true)
  @test niread(path).header isa NIfTI.NIfTI2Header && size(niread(path).raw, 4) == 32768
end

@testitem "NIfTI: round trip" tags = [:extensions] begin
  using NIfTI, LinearAlgebra
  path = joinpath(mktempdir(), "img.nii")
  c, s = cosd(20), sind(20)
  # oblique and reflected grids in both patient spaces, element types of NIfTI, 5 dimensions
  for (T, sp, D) in ((Int, LPS(), [1 0 0; 0 1 0; 0 0 1]), (UInt8, RAS(), [c -s 0; s c 0; 0 0 1]),
                     (Float64, LPS(), [1 0 0; 0 c -s; 0 s c] * Diagonal([1, 1, -1])),
                     (ComplexF32, RAS(), [0 0 1; 1 0 0; 0 -1 0]))
    g = GridGeometry((5, 4, 3); spacing=(0.75, 1.5, 2.25), origin=(12.5, -40.25, 7.0), direction=D, space=sp)
    data = rand(T, 5, 4, 3, 2, 2)
    @test_logs niwrite(path, Tomogram(data, g))
    back = @test_logs Tomogram(niread(path))
    @test parent(back) == data && eltype(back) == T && geometry(back) == g
    # without the description, as for other programs: the same voxels in RAS, up to the Float32 of the header
    vol = NIVolume(Tomogram(data, g))
    empty!(vol.extensions)
    ras = sp == RAS() ? g : transform_geometry(g, transform_between(LPS(), RAS()))
    @test space(Tomogram(vol)) == RAS() && isapprox(geometry(Tomogram(vol)), ras)
    # the qform, which a reader may prefer to the sform, places them the same
    vol.header.sform_code = 0
    @test isapprox(geometry(Tomogram(vol)), ras; atol=1e-4)
  end
  # a grid in DefaultSpace with the default origin and direction is written without codes, with only
  # its spacing (method 1 of nifti1.h), and comes back the same, without a warning
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25))
  data = rand(Float32, 4, 3, 2)
  @test_logs niwrite(path, Tomogram(data, g))
  h = niread(path).header
  @test (h.sform_code, h.qform_code, h.pixdim[2:4]) == (0, 0, (0.5, 2.0, 1.25))
  back = Tomogram(niread(path))
  @test parent(back) == data && isapprox(geometry(back), g)
  # a grid there with another origin, as a centered grid or a crop, or another direction loses the
  # positions of its voxels for other programs, with a warning; the description keeps them
  for other in (GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), center=(0, 0, 0)),
                GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), direction=[1 0 0; 0 1 0; 0 0 -1]))
    @test_logs (:warn, r"grid in DefaultSpace, not its origin and direction") niwrite(path, Tomogram(data, other))
    @test niread(path).header.sform_code == 0 && geometry(Tomogram(niread(path))) == other
  end
end

@testitem "NIfTI: units" tags = [:extensions] begin
  using NIfTI
  # an MPI grid in meters, in the space of a scanner: the file has millimeters, and without unit the call
  # throws, as the unit of that space is not known
  struct Scanner <: AbstractSpace end
  scanner(; kw...) = Tomogram(rand(Float32, 4, 3, 2), GridGeometry((4, 3, 2); spacing=(0.002, 0.002, 0.001),
                                                                    space=Scanner(), kw...))
  @test_throws ["ArgumentError", "unit=\"m\""] NIVolume(scanner())
  # other programs lose its positions, with one warning per grid, also for several images on it
  path = joinpath(mktempdir(), "mpi.nii")
  @test_logs (:warn, r"grid in Scanner, not its origin and direction") (:warn, r"grid in Scanner") begin
    foreach(_ -> niwrite(path, scanner(); unit="m"), 1:3)
    niwrite(path, scanner(; origin=(0.01, 0.0, 0.0)); unit="m")
  end
  @test niread(path).header.pixdim[2:4] == (2, 2, 1) && niread(path).header.xyzt_units == 2
  # the description keeps the grid in meters, which comes back in DefaultSpace, with a warning, as Tomograms does
  # not know the space by name
  back = @test_logs (:warn, r"lies in Scanner, a space that Tomograms does not know") Tomogram(niread(path))
  @test geometry(back) == GridGeometry((4, 3, 2); spacing=(0.002, 0.002, 0.001), origin=(0.01, 0.0, 0.0))
  # a slice without extent, as of a 2D calibration, is 1 mm thick in the file
  flat = GridGeometry((4, 3, 1); spacing=(0.002, 0.002, 0.0), space=Scanner())
  vol = @test_logs (:warn, r"grid in Scanner") NIVolume(Tomogram(rand(Float32, 4, 3, 1), flat); unit="m")
  @test vol.header.pixdim[2:4] == (2, 2, 1)
  # in LPS, with the positions
  lps = Tomogram(rand(Float32, 4, 3, 2), GridGeometry((4, 3, 2); spacing=(0.002, 0.002, 0.001),
                                                       origin=(0.01, 0.02, 0.03), space=LPS()))
  @test getaffine(NIVolume(lps; unit="m"))[1:3, :] ≈ [-2 0 0 -10; 0 -2 0 -20; 0 0 1 30]
  @test all(NIVolume(lps; unit="μm").header.pixdim[2:4] .≈ (2f-6, 2f-6, 1f-6))
  @test_throws ["ArgumentError", "\"μm\""] NIVolume(lps; unit="cm")
  # reading: lengths in meters (here with seconds for time) and in micrometers become millimeters
  A = Float32[0.5 0 0 1; 0 0.5 0 2; 0 0 0.5 3]
  meters = NIVolume(rand(Float32, 2, 2, 2); orientation=A, xyzt_units=0x09)
  @test spacing(geometry(@test_logs Tomogram(meters))) == [500, 500, 500]
  micrometers = NIVolume(rand(Float32, 2, 2, 2); orientation=A, xyzt_units=0x03)
  @test Tomograms.origin(geometry(Tomogram(micrometers))) ≈ [0.001, 0.002, 0.003]
end

@testitem "NIfTI: slices" tags = [:extensions] begin
  using NIfTI
  # one oblique slice as from an MRI reconstruction: complex, with echoes and with one coil and one
  # repetition, which the file leaves out; it has no distance to a neighbor, a spacing of 0, so its
  # thickness is the voxel width, also after reading
  c, s = cosd(20), sind(20)
  slice(thickness) = GridGeometry((4, 3, 1); spacing=(0.5, 2.0, 0.0), voxelsize=(0.5, 2.0, thickness),
                                  origin=(12.5, -40.25, 7.0), direction=[1 0 0; 0 c -s; 0 s c], space=LPS())
  data = rand(ComplexF32, 4, 3, 1, 2, 1, 1)
  axes = (x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), echo=NumericAxis([5.0, 10.0]; unit="ms"),
          coil=Base.OneTo(1), repetition=Base.OneTo(1))
  vol = NIVolume(Tomogram(data, slice(4.0); axes))
  @test vol.header.pixdim[2:4] == (0.5, 2, 4) && vol.raw == data[:, :, :, :, 1, 1]
  @test geometry(Tomogram(vol)) == slice(4.0)
  empty!(vol.extensions)
  @test geometry(Tomogram(vol)) ≈ transform_geometry(slice(4.0), transform_between(LPS(), RAS()))
  # a width of 1, at the same place, if the thickness is unknown, as in simulated data
  flat = NIVolume(Tomogram(data, slice(0.0); axes))
  @test flat.header.pixdim[2:4] == (0.5, 2, 1) && getaffine(flat)[:, [1, 2, 4]] == getaffine(vol)[:, [1, 2, 4]]
  # slices of 4 mm every 5 mm: the distance is the width, as it places them, also for one slice alone,
  # so that other programs can join the files of single slices
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 5.0), voxelsize=(0.5, 3.0, 4.0), space=RAS())
  stack = Tomogram(rand(Float32, 4, 3, 2), g)
  second = NIVolume(stack[x3=2:2])
  @test NIVolume(stack).header.pixdim[2:4] == (0.5, 2, 5)
  @test second.header.pixdim[4] == 5 && getaffine(second)[3, 4] == 5
end

@testitem "NIfTI: time axis" tags = [:extensions] begin
  using NIfTI, Unitful
  g = GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 2.0), space=RAS())
  # an MPI series as MPIFiles.jl gives it, with the contrasts first and frames 21.5 ms apart: the time axis
  # follows the grid as NIfTI's dimension 4, and the header holds its step and unit (code 8, s)
  frames = NumericAxis(range(0.0; step=0.0215, length=5); unit="s")
  data = rand(Float32, 2, 4, 3, 2, 5)
  img = Tomogram(data, g; axes=(contrast=Base.OneTo(2), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=frames))
  vol = NIVolume(img)
  @test vol.raw == permutedims(data, (2, 3, 4, 5, 1))
  @test (vol.header.toffset, vol.header.pixdim[5], vol.header.xyzt_units) == (0, 0.0215f0, 2 + 8)
  # the header alone, as for other programs
  empty!(vol.extensions)
  back = Tomogram(vol)
  @test dims(back) == (:x1, :x2, :x3, :time, :dim_5)
  # the step as the Float32 of the header
  @test isapprox(axis(back, :time), frames; rtol=1e-6) && Tomograms.unit(axis(back, :time)) == "s"
  # an image computed from one that was read is written with the same step
  @test NIVolume(2 .* back).header.pixdim[5] == 0.0215f0
  # the header's timing for the time axis t
  function written(t)
    axes = (x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=t)
    h = NIVolume(Tomogram(rand(Float32, 4, 3, 2, length(t)), g; axes)).header
    (h.toffset, h.pixdim[5], h.xyzt_units)
  end
  # times stored as a vector, from 2 s on; in μs, here as a unit of Unitful; the mean step of times that
  # deviate by less than a hundredth of it
  @test (@test_logs written(NumericAxis([2.0, 2.5, 3.0, 3.5]; unit="s"))) == (2, 0.5, 2 + 8)
  @test (@test_logs written(NumericAxis(0:250:1000; unit=u"μs"))) == (0, 250, 2 + 24)
  @test written(NumericAxis([0.0, 2.01, 4.0, 6.0]; unit="s")) == (0, 2, 2 + 8)
  # other times are lost for other programs, with one warning per axis: in minutes, without a unit, in uneven
  # steps, equal
  lost = (NumericAxis(1:3; unit="min"), NumericAxis(0:4), 0:0.5:2, NumericAxis([0.0, 1.0, 2.05, 3.0]; unit="s"),
          NumericAxis([1.0, 1.0, 1.0]; unit="s"))
  for t in lost
    @test (@test_logs (:warn, r"not their times") (written(t); written(t))) == (0, 0, 2)
  end
  # a range of integers only counts the frames
  @test (@test_logs written(3:5)) == (0, 0, 2)
  # a file has a time axis only with a step, a unit of time and more than one entry along dimension 4
  t = axis(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3); time_step=5, toffset=2, xyzt_units=0x12)), :time)
  @test t == 2:5:12 && Tomograms.unit(t) == "ms"
  @test :time ∉ dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3); time_step=2, xyzt_units=0x02)))
  @test :time ∉ dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 1); time_step=2, xyzt_units=0x0a)))
  @test :time ∉ dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3))))
end

@testitem "NIfTI: what is refused" tags = [:extensions] begin
  using NIfTI
  img = Tomogram(rand(Float32, 4, 3, 2), GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 2.0), space=LPS()))
  # a slice that dropped its third axis
  @test_throws ["ArgumentError", "img[z=k:k]"] NIVolume(img[x3=1])
  # a header or header extensions with the image, as its grid places the voxels, and keywords of NIfTI.jl
  # that would replace the grid
  h = NIVolume(img).header
  @test_throws ["ArgumentError", "NIVolume(img) instead"] NIVolume(h, img)
  @test_throws ["ArgumentError", "NIVolume(img) instead"] NIVolume(h, NIfTI.NIfTIExtension[], img)
  @test_throws ["ArgumentError", "NIVolume(img) instead"] NIVolume(img, [NIfTI.NIfTIExtension(6, zeros(UInt8, 8))])
  @test_throws MethodError NIVolume(img; orientation=zeros(Float32, 3, 4))
end

@testitem "NIfTI: import" tags = [:extensions] begin
  using NIfTI
  # an sform alone in aligned coordinates (code 2) and without units, as nibabel writes it, is in RAS
  # and in millimeters; template coordinates, here MNI 152 (code 4), are not the patient's, also if the
  # qform is (code 1)
  vol = NIVolume(rand(Float32, 3, 3, 3); orientation=Float32[0 -2 0 1; 3 0 0 2; 0 0 4 3], xyzt_units=0)
  vol.header.qform_code, vol.header.sform_code = 0, 2
  g = geometry(Tomogram(vol))
  @test space(g) == RAS() && spacing(g) == [3, 2, 4]
  vol.header.qform_code, vol.header.sform_code = 1, 4
  @test space(Tomogram(vol)) == DefaultSpace()
  # values that the header scales, as CT values stored with an intercept of -1024, become
  # floating-point numbers, scaled once also after niread, here of a file with a header extension
  raw = Int16[1 2; 3 4;;; 5 6; 7 8]
  path = joinpath(mktempdir(), "scaled.nii")
  vol = NIVolume(raw, [NIfTI.NIfTIExtension(6, zeros(UInt8, 5))]; scl_slope=1, scl_inter=-1024)
  niwrite(path, vol)
  back = @test_logs Tomogram(niread(path))
  @test parent(back) == raw .- 1024 && parent(back) isa Array{Float32}
  @test parent(Tomogram(NIVolume(raw; scl_slope=0.5))) == raw ./ 2
  # the stored values, without a copy, where the slope is 1 without an intercept, 0, or NaN, as in masks
  # of older versions of fMRIPrep
  for (scl_slope, scl_inter) in ((1, 0), (0, 5), (NaN, NaN))
    @test parent(Tomogram(NIVolume(raw; scl_slope, scl_inter))) === raw
  end
  # niwrite pads the extension of 8 + 5 bytes in vol to 16 and sets vox_offset of vol to 352 + 16: no gap
  @test_logs Tomogram(vol)
  # a gap between header and values, as in two files of OpenNeuro ds005934, which niread of NIfTI.jl 0.6.4
  # does not skip, gives a warning
  vol.header.vox_offset = 1296
  @test_logs (:warn, r"at byte 1296 of the file, .* from byte 368") Tomogram(vol)
  # data that is not an Array, such as the lazily byte-swapped data of a big-endian file, is copied
  @test parent(Tomogram(NIVolume(view(raw, :, :, :)))) isa Array
  # a 2D file is a grid of one voxel along the third axis; its sform is the identity, as in files of
  # saveImage from ImageUtils.jl, with a warning, as a width in pixdim, where 0 counts as 1, differs by
  # more than 1 %; the qform takes those widths; the volume itself stays as it is
  vol = NIVolume(rand(Float32, 4, 3); voxel_size=(1, 1.015, 0), orientation=Float32[1 0 0 0; 0 1 0 0; 0 0 1 0])
  back = @test_logs (:warn, r"\[1.0, 1.0, 1.0\] mm, pixdim \[1.0, 1.015, 1.0\] mm") Tomogram(vol)
  @test spacing(geometry(back)) == [1, 1, 1]
  vol.header.sform_code = 0
  g = geometry(@test_logs Tomogram(vol))
  @test size(g) == (4, 3, 1) && spacing(g) == [1, 1.015f0, 1] && isone(Tomograms.direction(g))
  @test vol.header.pixdim[4] == 0
  # an sform with axes 90.01 degrees apart, as in files of OpenNeuro ds001978, is a grid; one with a
  # larger shear, or with a width of 0, is not
  A = Float32[-2 0 0 90; 0 -1.9723474 -0.3310195 120; 0 -0.3314299 1.9724164 -60]
  g = geometry(Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=A)))
  @test isapprox(index_to_world(g, (101, 101, 51)), A * [100, 100, 50, 1]; atol=0.05)
  for A in (Float32[1 0.002 0 0; 0 1 0 0; 0 0 1 0], Float32[1 0 0 0; 0 1 0 0; 0 0 0 0])
    @test_throws ["ArgumentError", "resample"] Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=A))
  end
  # axes up to 7.6e-6 rad off a right angle, which a grid takes, stay as they are: an image computed from one
  # that was read lies exactly on its file, else ITK may refuse to combine the two
  rewritten(A) = getaffine(NIVolume(2 .* Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=A))))[1:3, :]
  A = Float32[1 7e-6 0 0; 0 1 0 0; 0 0 1 0]
  @test rewritten(A) == A
  A[1, 2] = 8e-6
  @test isapprox(rewritten(A), A; atol=1e-5)
end

@testitem "NIfTI: description" tags = [:extensions] begin
  using NIfTI
  path = joinpath(mktempdir(), "img.nii.gz")
  same(a, b) = parent(a) == parent(b) && eltype(a) == eltype(b) && Tomograms.domain(a) == Tomograms.domain(b)
  roundtrip(img; kw...) = (niwrite(path, img; kw...); Tomogram(niread(path)))
  # an MRI reconstruction as from MRIReco: an oblique grid in LPS with gaps between the slices, echo times in ms,
  # coils and one repetition, which the header leaves out; it comes back as it was, with the dictionary of the user
  c, s = cosd(20), sind(20)
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 5.0), voxelsize=(0.5, 2.0, 4.0), origin=(12.5, -40.25, 7.0),
                   direction=[1 0 0; 0 c -s; 0 s c], space=LPS())
  axes = (x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), echo=NumericAxis([2.1, 4.6]; unit="ms"), coil=Base.OneTo(3),
          repetition=Base.OneTo(1))
  mri = Tomogram(rand(ComplexF32, 4, 3, 2, 2, 3, 1), g; axes, meta=(quantity="MR signal",))
  user = Dict("subject" => "07", "flip angle" => 15, "sequence" => Dict("TR" => 25.0))
  back = @test_logs roundtrip(mri; meta=user)
  @test same(back, mri) && Tomograms.unit(axis(back, :echo)) == "ms" && meta(back) == user
  # the metadata of the image is not written
  @test meta(roundtrip(mri)) == NamedTuple()
  # labels, other vectors and Bool values on the centered grid of a CT in DefaultSpace
  ct = GridGeometry((4, 3, 2); spacing=(0.7, 0.7, 1.5), center=(0, 0, 0))
  img = Tomogram(rand(Bool, 2, 4, 3, 2, 2, 2), ct; axes=(contrast=CategoricalAxis(["T1", "T2"]), x=GridAxis(1),
                 y=GridAxis(2), z=GridAxis(3), coil=CategoricalAxis([3, 7]), b=[0.0, 1000.0]))
  @test same((@test_logs (:warn, r"grid in DefaultSpace, not its origin") roundtrip(img)), img)
  # a segmentation with two layers keeps its segments, without their meta
  labels = Tomogram(rand(UInt8.(0:2), 4, 3, 2, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                                                          layer=LayerAxis(2)))
  seg = Segmentation(labels, [Segment("liver", 1, 1, (color=:red,)), Segment("vessel", 1, 2), Segment("tumor", 2, 1)])
  back = roundtrip(seg)
  @test back isa Segmentation && same(back, seg)
  @test segments(back) == [Segment("liver", 1, 1), Segment("vessel", 1, 2), Segment("tumor", 2, 1)]
  # also without segments, as from Segmentation(g)
  back = roundtrip(Segmentation(g))
  @test back isa Segmentation && isempty(segments(back))
  # an MPI series in meters, in a space that Tomograms does not know by name, in a NIfTI-2 file: the grid comes
  # back in DefaultSpace, with a warning, and the frames in the order of the image
  struct Calibration <: AbstractSpace end
  frames = NumericAxis(range(0.0; step=0.0215, length=5); unit="s")
  grid(space) = GridGeometry((4, 3, 2); spacing=(0.002, 0.002, 0.001), center=(0.0, 0.0, 0.01), space)
  mpi = Tomogram(rand(Float32, 2, 4, 3, 2, 5), grid(Calibration());
                 axes=(contrast=Base.OneTo(2), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=frames))
  back = @test_logs (:warn, r"grid in Calibration, not its origin") (:warn, r"lies in Calibration") begin
    roundtrip(mpi; unit="m", nifti2=true)
  end
  @test parent(back) == parent(mpi) && dims(back) == dims(mpi) && axis(back, :time) == frames
  @test geometry(back) == grid(DefaultSpace())
  # axis values that TOML does not hold are left out, with a warning; a meta that it does not hold is refused
  sym = Tomogram(rand(Float32, 4, 3, 2, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                                                    contrast=CategoricalAxis([:T1, :T2])))
  @test axis((@test_logs (:warn, r"entries along contrast") roundtrip(sym)), :contrast) == Base.OneTo(2)
  # once also when a split writes them into every part
  paths = @test_logs (:warn, r"entries along contrast") niwrite(joinpath(mktempdir(), "sym.nii"), sym; split=:contrast)
  @test axis(Tomogram(niread.(paths)), :contrast) == Base.OneTo(2)
  for meta in (Dict("sequence" => :gre), Dict(1 => "07"))
    @test_throws ["ArgumentError", "dictionary that TOML holds"] niwrite(path, mri; meta)
  end
  # a description of another format version, as from a later version of Tomograms, is left with a warning
  vol = NIVolume(mri)
  later = replace(String(copy(vol.extensions[1].edata)), "tomograms_format = 1" => "tomograms_format = 2")
  vol.extensions[1] = NIfTI.NIfTIExtension(0, Vector{UInt8}(later))
  @test dims(@test_logs (:warn, r"format version 2") Tomogram(vol)) == (:x1, :x2, :x3, :dim_4, :dim_5)
end

@testitem "NIfTI: changed files" tags = [:extensions] begin
  using NIfTI
  # the description counts only while the file has the values, positions and times that were written: after
  # another value, as from a filter, scaled values, another position, as from a reorientation, or another time
  # step, the image comes from the header, with a warning
  img = Tomogram(rand(Float32, 4, 3, 2, 2), GridGeometry((4, 3, 2); space=LPS());
                 axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), echo=NumericAxis([2.1, 4.6]; unit="ms")))
  for change! in (vol -> vol.raw[1] += 1, vol -> vol.header.scl_slope = 2,
                  vol -> vol.header.srow_x = .-vol.header.srow_x,
                  vol -> vol.header.pixdim = Base.setindex(vol.header.pixdim, 2, 5))
    vol = NIVolume(img)
    change!(vol)
    @test dims(@test_logs (:warn, r"no longer those that niwrite") Tomogram(vol)) == (:x1, :x2, :x3, :dim_4)
  end
end

@testitem "NIfTI: split" tags = [:extensions] begin
  using NIfTI
  dir = mktempdir()
  same(a, b) = parent(a) == parent(b) && eltype(a) == eltype(b) && Tomograms.domain(a) == Tomograms.domain(b)
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 5.0), origin=(12.5, -40.25, 7.0), space=LPS())
  img = Tomogram(rand(ComplexF32, 4, 3, 2, 3, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                 echo=NumericAxis([2.1, 4.6, 7.1]; unit="ms"), coil=Base.OneTo(2)))
  # one file per echo, of 4 dimensions for other programs; each file is its part of the image
  paths = niwrite(joinpath(dir, "gre.nii.gz"), img; split=:echo)
  @test basename.(paths) == ["gre_echo-1.nii.gz", "gre_echo-2.nii.gz", "gre_echo-3.nii.gz"]
  @test size(niread(paths[2])) == (4, 3, 2, 2) && same(Tomogram(niread(paths[2])), img[echo=2:2])
  # all files, in any order, give back the image, also when split along two dimensions
  @test same(Tomogram(niread.(reverse(paths))), img)
  both = niwrite(joinpath(dir, "gre.nii"), img; split=(:echo, :coil))
  @test basename(both[4]) == "gre_echo-1_coil-2.nii" && same(Tomogram(niread.(both)), img)
  # the indices have leading zeros, so that the files sort in their order
  t = Tomogram(rand(Float32, 4, 3, 2, 10), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), t=1:10))
  @test basename.(niwrite(joinpath(dir, "t.nii"), t; split=:t))[[1, 10]] == ["t_t-01.nii", "t_t-10.nii"]
  # a vector of numbers keeps its type, also with the values 1 and 2
  b = Tomogram(rand(Float32, 4, 3, 2, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), b=[1.0, 2.0]))
  @test axis(Tomogram(niread.(niwrite(joinpath(dir, "b.nii"), b; split=:b))), :b) isa Vector{Float64}
  # refused: a missing or repeated part, parts of different writes, a changed part, a grid dimension, a segmentation
  @test_throws ["ArgumentError", "not the 3 parts"] Tomogram(niread.(paths[1:2]))
  @test_throws ["ArgumentError", "not the 3 parts"] Tomogram(niread.(paths[[1, 3, 3]]))
  other = niwrite(joinpath(dir, "other.nii"), img; split=:echo)
  @test_throws ["ArgumentError", "different images"] Tomogram(niread.([paths[1:2]; other[3]]))
  vols = niread.(paths)
  vols[2].raw[1] += 1
  @test_logs (:warn, r"no longer") (@test_throws ["ArgumentError", "file 2 of 3 is not an unchanged"] Tomogram(vols))
  @test_throws ["ArgumentError", "outside the grid"] niwrite(joinpath(dir, "z.nii"), img; split=:z)
  seg = Segmentation(Tomogram(zeros(UInt8, 4, 3, 2, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), t=1:2)),
                     Segment[])
  @test_throws ["ArgumentError", "segmentations"] niwrite(joinpath(dir, "seg.nii"), seg; split=:t)
end
