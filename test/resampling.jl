@testitem "Resampling: same grid and whole-voxel shifts" tags = [:resampling] begin
  g = GridGeometry((5, 4, 3); spacing=(1.0, 2.0, 0.5), origin=(0.0, 0.0, 0.0), space=LPS())
  data = reshape(Float32.(1:(2*5*4*3*3)), 2, 5, 4, 3, 3)
  img = Tomogram(data, g; axes=(a=CategoricalAxis(1:2), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), b=NumericAxis(1:3)))
  # on its own grid every output voxel is an input voxel center: the data, exactly
  for r in (NearestResampler(), LinearResampler(), BSplineResampler(0), BSplineResampler(1))
    out = resample(r, img, g)
    @test parent(out) == data
    @test geometry(out) === g && Tomograms.namedaxes(out) === Tomograms.namedaxes(img)
  end
  # a grid of 0 index dimensions, as from g[1, 1, 1]: the values as they are
  pt = Tomogram([1.0, 2.0, 3.0], g[1, 1, 1]; axes=(c=1:3,))
  @test all(r -> parent(resample(r, pt, g[1, 1, 1])) == [1.0, 2.0, 3.0], (NearestResampler(), LinearResampler()))
  # a grid shifted by two voxels along x reads the input two voxels further; beyond the input: fill
  shifted = GridGeometry((5, 4, 3); spacing=(1.0, 2.0, 0.5), origin=(2.0, 0.0, 0.0), space=LPS())
  for r in (NearestResampler(), LinearResampler())
    out = parent(resample(r, img, shifted; fillvalue=-1))
    @test out[:, 1:3, :, :, :] == data[:, 3:5, :, :, :]
    # the input extends half a voxel beyond its last center, so x = 4.5 still reads voxel 5
    @test all(==(-1), out[:, 4:5, :, :, :])
  end
end

@testitem "Resampling: linear images" tags = [:resampling] begin
  # f(i, j) = 3i - 2j + 7 at voxel (i, j); halfway between voxel centers the weights are 1/2 and
  # every sum is exact, so linear interpolation reproduces f exactly
  g = GridGeometry((6, 5); spacing=(1.0, 1.0), origin=(0.0, 0.0))
  f(i, j) = 3i - 2j + 7.0
  img = Tomogram([f(i, j) for i in 1:6, j in 1:5], g)
  half = GridGeometry((10, 8); spacing=(0.5, 0.5), origin=(0.5, 0.5))
  out = parent(resample(LinearResampler(), img, half))
  for j in CartesianIndices(size(half))
    x = Tomograms.index_to_world(half, Tuple(j))
    @test out[j] == f(x[1] + 1, x[2] + 1)
  end
  # B-splines of degree 2 and 3 with linear extrapolation at the boundary also reproduce linear
  # images; their prefilter solves a diagonally dominant system with condition number below 3, so
  # the error stays within a few eps of the largest value (bound: 64 eps * maximum)
  for degree in (2, 3)
    s = parent(resample(BSplineResampler(degree), img, half))
    @test maximum(abs, s .- out) <= 64 * eps(Float64) * maximum(abs, out)
  end
end

@testitem "Resampling: transforms" tags = [:resampling] begin
  struct Scanner <: AbstractSpace end
  # the input on a scanner grid; the output on an LPS grid rotated by 90 degrees about z
  gi = GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), space=Scanner())
  data = reshape(Float64.(1:24), 4, 3, 2)
  img = Tomogram(data, gi)
  # t maps LPS positions (the output's space) into scanner positions (the input's space)
  t = AffineTransform([0 1 0; -1 0 0; 0 0 1], [0, 0, 0]; source=LPS(), target=Scanner())
  go = GridGeometry((3, 4, 2); spacing=(1.0, 1.0, 1.0), origin=(-2.0, 0.0, 0.0), space=LPS())
  out = parent(resample(img, go, t))
  # output voxel (i, j, k) sits at LPS (i - 3, j - 1, k - 1), which t maps to scanner (j - 1, 3 - i, k - 1)
  @test out == [data[j, 4-i, k] for i in 1:3, j in 1:4, k in 1:2]
  # spaces are checked: no transform across spaces, and the transform in the right direction
  @test_throws ArgumentError resample(img, go)
  @test_throws ArgumentError resample(img, go, inv(t))
end

@testitem "Resampling: label maps" tags = [:resampling] begin
  g = GridGeometry((4, 4); spacing=(1.0, 1.0), origin=(0.0, 0.0))
  labels = Tomogram(UInt8[i > 2 ? 2 : 1 for i in 1:4, j in 1:4], g)
  # integer images default to nearest neighbor and keep their element type: no averaged labels
  @test Tomograms.default_resampler(labels) == NearestResampler()
  fine = GridGeometry((8, 8); spacing=(0.5, 0.5), origin=(-0.25, -0.25))
  out = resample(labels, fine)
  @test eltype(out) == UInt8
  @test Set(parent(out)) == Set(UInt8[1, 2])
  # masks in a BitArray, as from `data .> 0.5`, resample like the same values in an Array{Bool}
  mask = rand(Bool, 4, 4)
  for r in (NearestResampler(), LinearResampler())
    @test parent(resample(r, Tomogram(BitArray(mask), g), fine)) == parent(resample(r, Tomogram(mask, g), fine))
  end
  @test Tomograms.default_resampler(Tomogram(rand(4, 4), g)) == LinearResampler()
  # B-splines need the data on the CPU in an Array
  @test Tomograms.supports(BSplineResampler(3), labels)
  @test !Tomograms.supports(BSplineResampler(3), Tomogram(view(rand(4, 4), :, :), g))
end

@testitem "Resampling: grid axes in any order" tags = [:resampling] begin
  # the same image stored as (y, x): the geometry is unchanged, only the array order differs, and
  # every resampler gives the permuted result of the (x, y) image
  g = GridGeometry((6, 5); spacing=(1.0, 1.0), origin=(0.0, 0.0))
  f(i, j) = 3i - 2j + 7.0
  img = Tomogram([f(i, j) for i in 1:6, j in 1:5], g)
  yx = permutedims(img, (2, 1))
  @test Tomograms.griddims(yx) == (2, 1)
  half = GridGeometry((10, 8); spacing=(0.5, 0.5), origin=(0.5, 0.5))
  for r in (NearestResampler(), LinearResampler())
    @test parent(resample(r, yx, half)) == permutedims(parent(resample(r, img, half)))
  end
  # the B-spline prefilter runs along the other array order, so the results agree up to rounding
  # of the same diagonally dominant solves (bound: 64 eps * maximum)
  a = parent(resample(BSplineResampler(3), yx, half))
  b = permutedims(parent(resample(BSplineResampler(3), img, half)))
  @test maximum(abs, a .- b) <= 64 * eps(Float64) * maximum(abs, b)
end

@testitem "Resampling: requirements" tags = [:resampling] begin
  # a slice (2D grid in 3D space) needs a target with the same index and world dimensions
  volume = GridGeometry((4, 4, 4))
  slice = Tomogram(rand(4, 4), volume[:, :, 2])
  @test_throws ArgumentError resample(slice, GridGeometry((4, 4)))
  @test size(resample(slice, volume[:, :, 3])) == (4, 4)
  # the index map is at least Float32, also for Float16 data
  @test Tomograms.map_eltype(Float16) == Float32 && Tomograms.map_eltype(Float64) == Float64
  # the default fill value follows the output element type
  img = Tomogram(UInt8[1 2; 3 4], GridGeometry((2, 2)))
  out = resample(LinearResampler(), img, GridGeometry((2, 2); origin=(5.0, 5.0)))
  @test eltype(out) == Float32 && all(iszero, parent(out))
end

@testitem "Resampling: element type of the index map" tags = [:resampling] begin
  using Tomograms: index_map
  g64 = GridGeometry((4, 4); spacing=(1.0, 1.0))
  g32 = GridGeometry((4, 4); spacing=(0.5f0, 0.5f0), center=(0, 0))
  # derived from the grids and the transform, or given
  @test eltype(index_map(g32, g32).c) == Float32
  @test eltype(index_map(g32, g64).c) == Float64
  t = AffineTransform([1 0; 0 1], [0.5, 0.0]; source=DefaultSpace(), target=DefaultSpace())
  @test eltype(index_map(g32, g32, t).c) == Float64
  @test eltype(index_map(g64, g64; eltype=Float32).c) == Float32
  # resampling Float32 data on Float64 grids stays in Float32
  out = resample(Tomogram(rand(Float32, 4, 4), g64), g64)
  @test eltype(out) == Float32
end

# The resamplers of this package interpolate between voxel centers and do not use the voxel size:
# they refuse inputs with spacing 0; any voxel size of input or target works.
@testitem "Resampling: voxel size" tags = [:resampling] begin
  struct Custom <: AbstractResampler end
  Tomograms.supports(::Custom, img) = false
  for T in (Float32, Float64)
    @testset "$T" begin
      vol = GridGeometry((4, 4, 4); spacing=T.((1, 1, 1)), origin=(0, 0, 0))
      f(i, j, k) = T(i + 10j + 100k)
      img = Tomogram([f(i, j, k) for i in 1:4, j in 1:4, k in 1:4], vol)
      # a volume onto a slice with spacing 0 through the centers of z = 3: the values there
      slice = GridGeometry((4, 4, 1); spacing=T.((1, 1, 0)), origin=(0, 0, 2))
      for r in (NearestResampler(), LinearResampler(), BSplineResampler(1), BSplineResampler(3))
        @test parent(resample(r, img, slice)) ≈ parent(img)[:, :, 3:3]
      end
      # the voxel size of the target does not change the values
      thicktarget = GridGeometry((4, 4, 2); spacing=T.((1, 1, 1)), voxelsize=T.((1, 1, 3)), origin=(0, 0, 1))
      @test parent(resample(img, thicktarget)) == parent(resample(img, GridGeometry((4, 4, 2); spacing=T.((1, 1, 1)),
                                                                                 origin=(0, 0, 1))))
      # every second voxel: the voxel size stays, the image is still an input
      @test parent(resample(img[1:2:4, :, :], vol))[1, :, :] == parent(img)[1, :, :]
      @test parent(resample(img[:, 2:2:2, :], vol[:, 2:2, :])) == parent(img)[:, 2:2, :]
      # refused: spacing 0
      s = Tomogram(ones(T, 4, 4, 1), slice)
      for r in (NearestResampler(), LinearResampler(), BSplineResampler(1))
        @test !Tomograms.supports(r, s)
        @test_throws ArgumentError resample(r, s, vol)
      end
      @test occursin("positive spacing", (try resample(s, vol) catch e; e end).msg)
      # the voxel size of the input is not used: a slice 2 thick with spacing 1 reads half a spacing
      thick = Tomogram(ones(T, 4, 4, 1), GridGeometry((4, 4, 1); spacing=T.((1, 1, 1)), voxelsize=T.((1, 1, 2)),
                                                       origin=(0, 0, 2)))
      thin = Tomogram(ones(T, 4, 4, 1), GridGeometry((4, 4, 1); spacing=T.((1, 1, 1)), origin=(0, 0, 2)))
      for r in (NearestResampler(), LinearResampler(), BSplineResampler(1))
        @test Tomograms.supports(r, thick)
        @test parent(resample(r, thick, vol)) == parent(resample(r, thin, vol))
      end
      # the hint is only for the resamplers of this package
      @test !occursin("give the input grid", (try resample(Custom(), s, vol) catch e; e end).msg)
      # a slice whose voxel size is its spacing works: a slab one spacing thick
      slab = Tomogram(ones(T, 4, 4, 1), GridGeometry((4, 4, 1); spacing=T.((1, 1, 2)), origin=(0, 0, 2)))
      out = parent(resample(NearestResampler(), slab, vol))
      @test all(==(1), out[:, :, 2:4]) && all(==(0), out[:, :, 1])
      # the index map stays finite for an input axis with spacing 0, for resamplers of other packages
      m = Tomograms.index_map(vol, slice)
      @test all(isfinite, m.M) && all(isfinite, m.c) && m((2, 3, 4))[3] == 1
    end
  end
end
