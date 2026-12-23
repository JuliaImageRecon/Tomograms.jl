@testitem "AffineTransform" tags = [:transforms] begin
  using StaticArrays
  struct Scanner <: AbstractSpace end
  # 90 degrees about z and a shift: exact in floating point
  t = AffineTransform([0 -1 0; 1 0 0; 0 0 1], [0, 0, 120]; source=LPS(), target=Scanner())
  @test t((1.0, 0.0, 0.0)) == SVector(0.0, 1.0, 120.0)
  @test source(t) == LPS() && target(t) == Scanner()
  @test isbits(t)
  # the inverse swaps the spaces and undoes the map
  ti = inv(t)
  @test source(ti) == Scanner() && target(ti) == LPS()
  @test ti(t((1.0, 2.0, 3.0))) == SVector(1.0, 2.0, 3.0)
  # compose applies the first transform, then the second
  c = Tomograms.compose(ti, t)
  @test source(c) == LPS() && target(c) == LPS()
  @test c((1.0, 2.0, 3.0)) == SVector(1.0, 2.0, 3.0)
  # composing transforms whose spaces do not chain is an error
  @test_throws ArgumentError Tomograms.compose(t, t)
  # Base's composition operator
  @test (ti ∘ t)((1.0, 2.0, 3.0)) == c((1.0, 2.0, 3.0))
end

@testitem "LPS and RAS" tags = [:transforms] begin
  using StaticArrays
  t = transform_between(LPS(), RAS())
  @test t((1.0, 2.0, 3.0)) == SVector(-1.0, -2.0, 3.0)
  @test transform_between(RAS(), LPS())(t((1.0, 2.0, 3.0))) == SVector(1.0, 2.0, 3.0)
  # a geometry written in RAS describes the same voxels: every voxel center maps to its RAS position
  g = GridGeometry((4, 3, 2); spacing=(0.5, 1.0, 2.0), origin=(1.0, 2.0, 3.0), space=LPS())
  h = transform_geometry(g, t)
  @test space(h) == RAS()
  for i in CartesianIndices(size(g))
    @test index_to_world(h, Tuple(i)) == t(index_to_world(g, Tuple(i)))
  end
  @test_throws ArgumentError transform_geometry(h, t)
  # the result keeps the element type of the grid; the keyword chooses another
  g32 = GridGeometry((4, 3, 2); spacing=(0.5f0, 1.0f0, 2.0f0), origin=(1.0f0, 2.0f0, 3.0f0), space=LPS())
  h32 = transform_geometry(g32, t)
  @test eltype(h32) == Float32
  @test index_to_world(h32, (2, 3, 1)) == t(index_to_world(g32, (2, 3, 1)))
  @test eltype(transform_geometry(g32, t; eltype=Float64)) == Float64
  @inferred transform_geometry(g32, t)
  # also when the transform is the one in the lower precision
  t32 = AffineTransform(Float32[-1 0 0; 0 -1 0; 0 0 1], zeros(Float32, 3); source=LPS(), target=RAS())
  @test eltype(transform_geometry(g, t32)) == Float64
  # a shear between the index axes leaves no grid
  shear = AffineTransform([1 0.5 0; 0 1 0; 0 0 1], zeros(3); source=LPS(), target=RAS())
  @test_throws ArgumentError transform_geometry(g, shear)
  @test_throws ArgumentError transform_geometry(g, AffineTransform(zeros(3, 3), zeros(3); source=LPS(), target=RAS()))
  # a scaling keeps the grid: spacing and voxel size scale, the voxels keep their places
  gv = GridGeometry((4, 3, 2); spacing=(1.0, 2.0, 1.0), voxelsize=(1.0, 2.0, 3.0), origin=(1.0, 2.0, 3.0), space=LPS())
  for A in ([2.0 0 0; 0 2.0 0; 0 0 2.0], [0.5 0 0; 0 3.0 0; 0 0 1.0], 2.0 .* [0 -1.0 0; 1.0 0 0; 0 0 1.0])
    ts = AffineTransform(A, [1.0, -2.0, 0.5]; source=LPS(), target=RAS())
    h = transform_geometry(gv, ts)
    @test all(i -> index_to_world(h, Tuple(i)) ≈ ts(index_to_world(gv, Tuple(i))), CartesianIndices(size(gv)))
    @test voxelsize(h) ≈ voxelsize(gv) .* (spacing(h) ./ spacing(gv))
  end
  # a slice in 3D scales along its two index axes
  sl = gv[:, :, 1]
  hs = transform_geometry(sl, AffineTransform(2.0 * [1.0 0 0; 0 1.0 0; 0 0 1.0], zeros(3); source=LPS(), target=RAS()))
  @test spacing(hs) ≈ 2 .* spacing(sl) && index_to_world(hs, (4, 3)) ≈ 2 .* index_to_world(sl, (4, 3))
end

@testitem "TransformSeries" tags = [:transforms] begin
  using LinearAlgebra
  struct Scanner <: AbstractSpace end
  struct Bed <: AbstractSpace end
  # the bed moves 2 mm along z per frame; a position in the scanner lies 2k mm further on the bed
  shift(k) = AffineTransform(Matrix(1.0I, 3, 3), [0.0, 0.0, 2.0k]; source=Scanner(), target=Bed())
  ts = TransformSeries([shift(k) for k in 0:2])
  @test source(ts) == Scanner() && target(ts) == Bed() && length(ts) == 3 && Tomograms.seriesdim(ts) == :time
  @test ts isa AbstractVaryingTransform && ts isa AbstractSpatialTransform
  @test ts[2]([1.0, 2.0, 3.0]) ≈ [1.0, 2.0, 5.0]
  @test inv(ts)[3]([0.0, 0.0, 4.0]) ≈ [0.0, 0.0, 0.0] && source(inv(ts)) == Bed()
  # composing with single transforms on either side
  struct Room <: AbstractSpace end
  toroom = AffineTransform(Matrix(1.0I, 3, 3), [10.0, 0.0, 0.0]; source=Bed(), target=Room())
  @test (toroom ∘ ts)[3]([0.0, 0.0, 0.0]) ≈ [10.0, 0.0, 4.0] && target(toroom ∘ ts) == Room()
  @test_throws ArgumentError Tomograms.compose(ts, toroom)
  # checks: not empty, one pair of spaces
  @test_throws ArgumentError TransformSeries(AffineTransform[])
  @test_throws ArgumentError TransformSeries([shift(0), toroom])

  # a slab of one voxel along z in the scanner, three frames of the moving bed
  scanner = GridGeometry((4, 4, 1); spacing=(1.0, 1.0, 2.0), center=(0, 0, 0), space=Scanner())
  data = cat([fill(Float64(k), 4, 4, 1) for k in 1:3]...; dims=4)
  img = Tomogram(data, scanner; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=NumericAxis([0.0, 0.5, 1.0]; unit="s")))
  bed = GridGeometry((4, 4, 6); spacing=(1.0, 1.0, 2.0), center=(0, 0, 5.0), space=Bed())
  r = resample(NearestResampler(), img, bed, inv(ts); fillvalue=NaN)
  @test r isa Tomogram && size(r) == (4, 4, 6, 3) && geometry(r) === bed && axis(r, :time) == [0.0, 0.5, 1.0]
  # frame k covers the bed slab at z = 2(k - 1), the voxel index k; the others get the fill value
  for k in 1:3
    @test all(==(k), parent(r)[:, :, k, k])
    @test all(isnan, parent(r)[:, :, setdiff(1:6, k), k])
    @test isequal(parent(r)[:, :, :, k], parent(resample(NearestResampler(), img[time=k], bed, inv(ts)[k]; fillvalue=NaN)))
  end
  # combined over time, counting only covered voxels: the frames side by side on the bed
  covered = .!isnan.(parent(r))
  stitched = dropdims(sum(ifelse.(covered, parent(r), 0.0); dims=4) ./ max.(sum(covered; dims=4), 1); dims=4)
  @test stitched[1, 1, 1:3] == [1.0, 2.0, 3.0] && all(iszero, stitched[:, :, 4:6])
  # the default resampler, segmentations and the checks
  @test resample(img, bed, inv(ts); fillvalue=NaN) isa Tomogram
  seg = Segmentation(Tomogram(UInt8.(data .== 2), scanner; axes=Tomograms.namedaxes(img)), ["frame two"])
  @test resample(seg, bed, inv(ts)) isa Segmentation
  @test_throws ArgumentError resample(img, bed, ts)                                     # wrong direction
  @test_throws DimensionMismatch resample(img, bed, TransformSeries([inv(shift(k)) for k in 0:1]))
  @test_throws ArgumentError resample(img, bed, TransformSeries([inv(shift(k)) for k in 0:2]; dim=:echo))
  # a target grid with other numbers of dimensions is refused before any frame is resampled
  @test_throws ArgumentError resample(img, GridGeometry((4, 4); space=Bed()), inv(ts))
end

@testitem "TransformSeries on other devices" tags = [:transforms, :gpu] setup = [Device] begin
  using LinearAlgebra
  struct Scanner <: AbstractSpace end
  struct Bed <: AbstractSpace end
  ts = TransformSeries([AffineTransform(Matrix(1.0I, 3, 3), [0.0, 0.0, 2.0k]; source=Bed(), target=Scanner()) for k in 0:2])
  scanner = GridGeometry((4, 4, 1); spacing=(1.0, 1.0, 2.0), space=Scanner())
  img = Tomogram(rand(Float32, 4, 4, 1, 3), scanner; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=1:3))
  bed = GridGeometry((4, 4, 6); spacing=(1.0, 1.0, 2.0), space=Bed())
  allowscalar(false)
  r = resample(adapt(DeviceArray, img), bed, ts)
  @test parent(r) isa DeviceArray && Array(parent(r)) == parent(resample(img, bed, ts))
  # with the frames first, resample! gets views of the output that are not DeviceArrays themselves
  tfirst = permutedims(img, (4, 1, 2, 3))
  @test Array(parent(resample(adapt(DeviceArray, tfirst), bed, ts))) == parent(resample(tfirst, bed, ts))
  allowscalar(true)
end
