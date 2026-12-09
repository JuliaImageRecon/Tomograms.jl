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

@testitem "NIfTI: export" tags = [:extensions] begin
  using NIfTI, JLArrays, Adapt
  # a grid in LPS, turned by 90 degrees about z, with z flipped; the echoes come before the grid
  g = GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), origin=(10.0, -20.0, 30.0),
                   direction=[0 -1 0; 1 0 0; 0 0 -1], space=LPS())
  data = reshape(Float32.(1:48), 2, 4, 3, 2)
  img = Tomogram(data, g; dims=(echo=NumericAxis([5.0, 10.0]; unit="ms"), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
  vol = NIVolume(img)
  h = vol.header
  # the grid dimensions first, in the order of the index axes, whatever the order of the array
  @test vol.raw == permutedims(data, (2, 3, 4, 1))
  @test NIVolume(permutedims(img, (4, 2, 1, 3))).raw == vol.raw
  # voxel (2, 3, 1) lies at (10, -20, 30) + direction * (0.5, 4, 0) = (6, -19.5, 30) in LPS; NIfTI
  # counts it from 0, as (1, 2, 0), in RAS, where x and y change sign
  @test getaffine(h) * [1, 2, 0, 1] == [-6.0, 19.5, 30.0, 1.0]
  # the spacing as voxel widths, which ITK reads as its spacing; an sform without a qform
  @test h.pixdim[2:4] == (0.5, 2.0, 1.25)
  @test (h.sform_code, h.qform_code) == (1, 0)
  # echo times are not NIfTI's time: dimension 4 has no step and no unit of time (2 is mm)
  @test (h.toffset, h.pixdim[5], h.xyzt_units) == (0, 0, 2)
  # data on a GPU is copied to the CPU, without scalar indexing
  JLArrays.allowscalar(false)
  @test NIVolume(adapt(JLArray, img)).raw == vol.raw
  JLArrays.allowscalar(true)
end

@testitem "NIfTI: round trip" tags = [:extensions] begin
  using NIfTI, LinearAlgebra
  path = joinpath(mktempdir(), "img.nii")
  c, s = cosd(20), sind(20)
  # oblique and reflected grids in both patient spaces, element types of NIfTI, 5 dimensions
  for (T, sp, D) in ((Int16, LPS(), [1 0 0; 0 1 0; 0 0 1]), (UInt8, RAS(), [c -s 0; s c 0; 0 0 1]),
                     (Float64, LPS(), [1 0 0; 0 c -s; 0 s c] * Diagonal([1, 1, -1])),
                     (ComplexF32, RAS(), [0 0 1; 1 0 0; 0 1 0]))
    g = GridGeometry((5, 4, 3); spacing=(0.75, 1.5, 2.25), origin=(12.5, -40.25, 7.0), direction=D, space=sp)
    data = rand(T, 5, 4, 3, 2, 2)
    @test_logs niwrite(path, Tomogram(data, g))
    back = Tomogram(niread(path))
    @test parent(back) == data && eltype(back) == T
    # the same voxels, written in RAS, up to the Float32 of the header
    ras = sp == RAS() ? g : transform_geometry(g, transform_between(LPS(), RAS()))
    @test space(back) == RAS() && isapprox(geometry(back), ras)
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
  # a grid there with another origin or direction loses the positions of its voxels, with a warning
  for other in (GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), origin=(1.0, 2.0, 3.0)),
                GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), direction=[1 0 0; 0 1 0; 0 0 -1]))
    @test_logs (:warn, r"grid in DefaultSpace, not the positions") NIVolume(Tomogram(data, other))
  end
  # so does a grid in a space of another package; the warning comes once per type of space, also
  # when a loop writes many files, and the next type of space gets its own
  struct Session <: AbstractSpace
    id::Int
  end
  sessions = [Tomogram(data, GridGeometry((4, 3, 2); spacing=(0.5, 2.0, 1.25), space=Session(k))) for k in 1:3]
  @test_logs (:warn, r"grid in Session, not the positions .* space=LPS\(\)") (:warn, r"grid in DefaultSpace") begin
    foreach(s -> niwrite(path, s), sessions)
    NIVolume(Tomogram(data, GridGeometry((4, 3, 2); origin=(1.0, 2.0, 3.0))))
  end
end

@testitem "NIfTI: time axis" tags = [:extensions] begin
  using NIfTI
  g = GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 2.0), space=RAS())
  data = rand(Float32, 2, 4, 3, 2, 5)
  # an MPI series with the contrasts first, 21.5 ms per frame from 1 s on: the time axis follows the
  # grid as NIfTI's dimension 4, and the header holds its first value, step and unit (code 8, s)
  frames = NumericAxis(1.0 .+ 0.0215 .* (0:4); unit="s")
  img = Tomogram(data, g; dims=(contrast=CategoricalAxis(["A", "B"]), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=frames))
  vol = NIVolume(img)
  @test vol.raw == permutedims(data, (2, 3, 4, 5, 1))
  @test (vol.header.toffset, vol.header.pixdim[5], vol.header.xyzt_units) == (1, 0.0215f0, 2 + 8)
  path = joinpath(mktempdir(), "series.nii")
  niwrite(path, img)
  back = Tomogram(niread(path))
  @test keys(Tomograms.dims(back)) == (:x1, :x2, :x3, :time, :dim_5)
  @test Tomograms.dims(back).time ≈ frames && Tomograms.unit(Tomograms.dims(back).time) == "s"
  # the header's timing for the time axis t: in μs, code 24; none for uneven or falling steps, for
  # times that its Float32 numbers do not give back to a hundredth of a step, and for minutes
  function written(t)
    h = NIVolume(Tomogram(rand(Float32, 4, 3, 2, length(t)), g; dims=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=t))).header
    (h.toffset, h.pixdim[5], h.xyzt_units)
  end
  @test written(NumericAxis(0:250:1000; unit="μs")) == (0, 250, 2 + 24)
  @test written(NumericAxis([0.0, 0.5, 2.0, 2.5, 3.0]; unit="s")) == (0, 0, 2)
  @test written(NumericAxis(3.0:-0.5:1.0; unit="s")) == (0, 0, 2)
  @test written(NumericAxis(1.7e9 + 0.25 .+ (0:4); unit="s")) == (0, 0, 2)
  @test written(NumericAxis(0:4; unit="min")) == (0, 0, 2)
  # a file has a time axis only with a step, a unit of time and more than one entry along dimension 4
  t = Tomograms.dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3); time_step=5, toffset=2, xyzt_units=0x12))).time
  @test t == 2:5:12 && Tomograms.unit(t) == "ms"
  @test :time ∉ keys(Tomograms.dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3); time_step=2, xyzt_units=0x02))))
  @test :time ∉ keys(Tomograms.dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 1); time_step=2, xyzt_units=0x0a))))
  # nor with a unit of frequency (code 32, Hz), nor with the defaults of NIfTI.jl, which have no step
  @test :time ∉ keys(Tomograms.dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3); time_step=2, xyzt_units=0x22))))
  @test :time ∉ keys(Tomograms.dims(Tomogram(NIVolume(rand(Float32, 2, 2, 2, 3)))))
end

@testitem "NIfTI: what is refused" tags = [:extensions] begin
  using NIfTI
  g = GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 2.0), space=LPS())
  img = Tomogram(rand(Float32, 4, 3, 2), g)
  # a slice that dropped its third axis; with the axis, it is written
  @test_throws ArgumentError NIVolume(img[x3=1])
  @test size(NIVolume(img[x3=1:1]).raw) == (4, 3, 1)
  # a spacing of 0, more than 7 dimensions, and masks of Bool, with a hint
  single = GridGeometry((4, 3, 1); spacing=(1.0, 1.0, 0.0), voxelsize=(1.0, 1.0, 2.0), space=LPS())
  @test_throws ArgumentError NIVolume(Tomogram(rand(Float32, 4, 3, 1), single))
  @test size(NIVolume(Tomogram(rand(Float32, 4, 3, 2, 1, 1, 1, 2), g)).raw) == (4, 3, 2, 1, 1, 1, 2)
  @test_throws ArgumentError NIVolume(Tomogram(rand(Float32, 4, 3, 2, 1, 1, 1, 1, 2), g))
  @test_throws "UInt8.(img)" NIVolume(Tomogram(rand(Bool, 4, 3, 2), g))
end

@testitem "NIfTI: import" tags = [:extensions] begin
  using NIfTI
  # only a qform: a half turn about z, and qfac = -1 flips the third axis; voxel 0 at (10, 20, 30)
  vol = NIVolume(rand(Float32, 3, 3, 3); voxel_size=(2, 3, 4), qfac=-1.0f0, quatern_d=1,
                 qoffset_x=10, qoffset_y=20, qoffset_z=30)
  g = geometry(Tomogram(vol))
  @test space(g) == RAS() && index_to_world(g, (2, 2, 2)) == [8, 17, 26]
  # an sform alone in aligned coordinates (code 2), as nibabel writes it, is in RAS; template
  # coordinates, here MNI 152 (code 4), are not the patient's
  vol = NIVolume(rand(Float32, 3, 3, 3); orientation=Float32[0 -2 0 1; 3 0 0 2; 0 0 4 3])
  vol.header.qform_code, vol.header.sform_code = 0, 2
  @test space(Tomogram(vol)) == RAS()
  vol.header.sform_code = 4
  @test space(Tomogram(vol)) == DefaultSpace()
  # lengths in meters (here with seconds for time) and in micrometers become millimeters
  A = Float32[0.5 0 0 1; 0 0.5 0 2; 0 0 0.5 3]
  @test spacing(geometry(Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=A, xyzt_units=0x09)))) == [500, 500, 500]
  @test Tomograms.origin(geometry(Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=A, xyzt_units=0x03)))) ≈
        [0.001, 0.002, 0.003]
  # values that the header scales, as CT values stored with an intercept of -1024, become
  # floating-point numbers, scaled once also after niread
  raw = Int16[1 2; 3 4;;; 5 6; 7 8]
  path = joinpath(mktempdir(), "scaled.nii")
  niwrite(path, NIVolume(raw; scl_slope=1, scl_inter=-1024))
  back = Tomogram(niread(path))
  @test parent(back) == raw .- 1024 && eltype(back) == Float32
  # the stored values, without a copy, where the slope is 0, or 1 without an intercept
  @test parent(Tomogram(NIVolume(raw; scl_slope=1, scl_inter=0))) === raw
  @test parent(Tomogram(NIVolume(raw; scl_slope=0, scl_inter=5))) === raw
  # data that is not an Array, such as the lazily byte-swapped data of a big-endian file, is copied
  @test parent(Tomogram(NIVolume(view(raw, :, :, :)))) isa Array
  # a 2D file is a grid of one voxel along the third axis
  @test size(Tomogram(NIVolume(rand(Float32, 4, 3); orientation=Float32[1 0 0 0; 0 1 0 0; 0 0 1 0]))) == (4, 3, 1)
  # an sform with a shear has no grid geometry
  @test_throws ArgumentError Tomogram(NIVolume(rand(Float32, 2, 2, 2); orientation=Float32[1 1 0 0; 0 1 0 0; 0 0 1 0]))
end
