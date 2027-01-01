@testsnippet MPIImage begin
  # (contrast, x, y, z, time) with the grid dimensions in the middle, as MPI reconstructions have
  g = GridGeometry((4, 3, 2); spacing=(0.5, 1.0, 2.0), origin=(1.0, 2.0, 3.0), space=LPS())
  data = reshape(Float32.(1:(2*4*3*2*5)), 2, 4, 3, 2, 5)
  img = Tomogram(data, g; axes=(contrast=CategoricalAxis(["A", "B"]), x=GridAxis(1), y=GridAxis(2),
                                    z=GridAxis(3), time=NumericAxis(0.0:0.25:1.0; unit="s")),
                     meta=(note="test",))
end

@testitem "Axes" tags = [:images] begin
  # numeric and categorical axes are vectors of their values
  t = NumericAxis(0.0:0.5:2.0; unit="s")
  @test t == [0.0, 0.5, 1.0, 1.5, 2.0] && first(t) == 0.0 && Tomograms.unit(t) == "s"
  @test t[2:3] isa NumericAxis && Tomograms.unit(t[2:3]) == "s"
  c = CategoricalAxis(["A", "B"])
  @test c == ["A", "B"] && Tomograms.unit(c) === nothing
  # values: the nearest coordinate on numeric axes, within half a gap at the ends; equal labels
  @test Tomograms.indexof(t, 0.6) == 2
  @test Tomograms.indexof(t, 2.2) == 5
  @test_throws ArgumentError Tomograms.indexof(t, 2.3)
  # uneven axes: every value between the ends has a nearest coordinate
  uneven = [0.0, 1.0, 10.0]
  @test Tomograms.indexof(uneven, 4.0) == 2 && Tomograms.indexof(uneven, 5.6) == 3
  @test Tomograms.indexof(uneven, 14.5) == 3 && Tomograms.indexof(uneven, -0.5) == 1
  @test_throws ArgumentError Tomograms.indexof(uneven, 14.6)
  @test_throws ArgumentError Tomograms.indexof(uneven, -0.6)
  @test Tomograms.indexof(c, "B") == 2
  # numbers on a categorical axis are labels, not coordinates
  coils = CategoricalAxis([3, 7, 9])
  @test Tomograms.indexof(coils, 7) == 2
  @test_throws ArgumentError Tomograms.indexof(coils, 8)
end

@testitem "Tomogram: construction" tags = [:images] setup = [MPIImage] begin
  @test size(img) == size(data)
  @test parent(img) === data
  @test geometry(img) === g
  @test Tomograms.griddims(img) == (2, 3, 4)
  @test dims(img) == (:contrast, :x, :y, :z, :time)
  @test space(img) == LPS()
  # without dims: the grid axes x1, x2, ... first, then index vectors
  d = Tomograms.namedaxes(Tomogram(rand(4, 3, 2, 7), g))
  @test keys(d) == (:x1, :x2, :x3, :dim_4) && d.x2 == GridAxis(2) && d.dim_4 == 1:7
  # sizes of data, geometry and axes must agree, and every index axis needs one GridAxis
  @test_throws DimensionMismatch Tomogram(data, g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                                                             a=1:2, b=1:5))
  @test_throws ArgumentError Tomogram(data, g; axes=(a=1:2, x=GridAxis(1), y=GridAxis(1), z=GridAxis(3), b=1:5))
  @test_throws DimensionMismatch Tomogram(data, g; axes=(contrast=["A"], x=GridAxis(1), y=GridAxis(2),
                                                             z=GridAxis(3), time=1:5))
  @test_throws ArgumentError Tomogram(data, g; axes=(contrast=1:2, x=GridAxis(1)))
end

@testitem "Tomogram: selections keep the geometry" tags = [:images] setup = [MPIImage] begin
  # values are those of the parent; voxel positions are those of the full grid
  s = img[:, 2:4, :, 2, 1:2:5]
  @test parent(s) == data[:, 2:4, :, 2, 1:2:5]
  @test Tomograms.griddims(s) == (2, 3)
  @test index_to_world(geometry(s), (1, 1)) == index_to_world(g, (2, 1, 2))
  @test axis(s, :time) == [0.0, 0.5, 1.0]
  # an integer drops the dimension; a dropped grid axis renumbers the remaining ones
  v = view(img, 1, :, 2, :, 3)
  @test v isa Tomogram && dims(v) == (:x, :z)
  @test axis(v, :z) == GridAxis(2) && parent(v) == data[1, :, 2, :, 3]
  # by name, integers and ranges are indices
  @test parent(img[contrast=2, time=3]) == data[2, :, :, :, 3]
  @test parent(img[x=2:3]) == data[:, 2:3, :, :, :]
  @test_throws ArgumentError img[time=0.5]
  @test_throws ArgumentError img[echo=1]
  # by value with selectvalue: the nearest time within half a step, the equal label
  @test parent(selectvalue(img; contrast="B", time=0.5)) == data[2, :, :, :, 3]
  @test parent(selectvalue(img; contrast="A", time=0.6)) == data[1, :, :, :, 3]
  @test_throws ArgumentError selectvalue(img; time=1.2)
  @test_throws ArgumentError selectvalue(img; contrast="C")
  @test_throws ArgumentError selectvalue(img; x=1.0)
  # integers on all grid dimensions leave a plain array
  @test img[1, 1, 1, 1, :] == data[1, 1, 1, 1, :]
  @test img[1, 2, 3, 2, 4] == data[1, 2, 3, 2, 4]
end

@testitem "Tomogram: permutedims and reverse" tags = [:images] setup = [MPIImage] begin
  # permutedims reorders data and dims; the geometry and every voxel position stay
  p = permutedims(img, (5, 4, 3, 2, 1))
  @test parent(p) == permutedims(data, (5, 4, 3, 2, 1))
  @test geometry(p) === g && Tomograms.griddims(p) == (4, 3, 2)
  @test dims(p) == (:time, :z, :y, :x, :contrast)
  # reversing a grid dimension keeps every voxel at its position: the geometry flips with it
  r = reverse(img; dims=2)
  @test parent(r) == reverse(data; dims=2)
  for i in 1:4
    @test index_to_world(geometry(r), (i, 1, 1)) == index_to_world(g, (5 - i, 1, 1))
  end
  # reversing a value axis reverses its values
  @test axis(reverse(img; dims=5), :time) == [1.0, 0.75, 0.5, 0.25, 0.0]
end

@testitem "Tomogram: broadcasting and similar" tags = [:images] setup = [MPIImage] begin
  b = 2 .* img .+ 1
  @test b isa Tomogram && geometry(b) === g && Tomograms.namedaxes(b) === Tomograms.namedaxes(img) && meta(b) === meta(img)
  @test parent(b) == 2 .* data .+ 1
  c = similar(img)
  c .= img .^ 2
  @test parent(c) == data .^ 2 && geometry(c) === g
  @test copy(img) == img && parent(copy(img)) !== data
end

@testitem "Tomogram: similar" tags = [:images] setup = [MPIImage] begin
  # without a size: an image on the same grid, with the dimensions and metadata
  for c in (similar(img), similar(img, Float64))
    @test c isa Tomogram && geometry(c) === g && Tomograms.namedaxes(c) === Tomograms.namedaxes(img) && meta(c) === meta(img)
  end
  @test eltype(similar(img, Float64)) == Float64 && size(similar(img)) == size(img)
  # with a size: a plain array like the data, also for the size of the image
  @test similar(img, Float64, (3, 2)) isa Matrix{Float64}
  @test similar(img, Float32, size(img)) isa Array{Float32,5}
  # so selections that place voxels elsewhere at the same size give a plain array, not the old geometry
  perm = img[:, [4, 3, 2, 1], :, :, :]
  @test perm isa Array{Float32,5} && perm == data[:, [4, 3, 2, 1], :, :, :]
  @test img[parent(img) .> 10] isa Vector{Float32}
  # on another grid: grid dimensions from the grid, the others from the image
  fine = GridGeometry((8, 6, 4); spacing=(0.25, 0.5, 1.0), origin=(0.875, 1.75, 2.5), space=LPS())
  f = similar(img, Float64, fine)
  @test f isa Tomogram{Float64,5} && size(f) == (2, 8, 6, 4, 5) && geometry(f) === fine
  @test Tomograms.namedaxes(f) === Tomograms.namedaxes(img) && meta(f) === meta(img)
  @test_throws ArgumentError similar(img, Float64, GridGeometry((8, 6)))
  # permuted dimensions: each grid dimension gets the size of its index axis
  p = permutedims(img, (5, 4, 3, 2, 1))
  @test size(similar(p, Float32, fine)) == (5, 4, 6, 8, 2)
  # every form is inferred
  @inferred similar(img)
  @inferred similar(img, Float64)
  @inferred similar(img, Float64, (3, 2))
  @inferred similar(img, Float64, fine)
end

@testitem "Tomogram: map" tags = [:images] setup = [MPIImage] begin
  # map is elementwise: the result keeps grid, dimensions and metadata, like broadcasting
  m = map(x -> 2x, img)
  @test m isa Tomogram && geometry(m) === g && Tomograms.namedaxes(m) === Tomograms.namedaxes(img) && meta(m) === meta(img)
  @test parent(m) == 2 .* data && m == (x -> 2x).(img)
  @inferred map(x -> 2x, img)
  # several arguments: images on the same grid, or arrays of the same size
  @test map(+, img, img) == parent(img) .* 2 && map(+, img, img) isa Tomogram
  @test map(+, img, data) isa Tomogram
  other = Tomogram(data, GridGeometry((4, 3, 2); space=LPS()); axes=Tomograms.namedaxes(img))
  @test_throws ArgumentError map(+, img, other)
  # no expansion of dimensions, unlike broadcasting
  @test_throws DimensionMismatch map(+, img, ones(Float32, 2))
  # a segmentation maps its labels into a plain image
  seg = Segmentation(Tomogram(UInt8[0 1; 2 0], GridGeometry((2, 2))), ["a", "b"])
  @test map(x -> x + 1, seg) isa Tomogram && !(map(x -> x + 1, seg) isa Segmentation)
end

@testitem "Tomogram: adapt to other devices" tags = [:images, :gpu] setup = [MPIImage, Device] begin
  # adapt moves the data and keeps geometry, dimensions and metadata
  d = adapt(DeviceArray, img)
  @test parent(d) isa DeviceArray && geometry(d) === g && Tomograms.namedaxes(d) === Tomograms.namedaxes(img) && meta(d) === meta(img)
  back = adapt(Array, d)
  @test parent(back) isa Array && back == img
  allowscalar(false)
  # selections, broadcasting and similar stay on the device
  @test parent(d[2, :, :, :, 3]) isa DeviceArray && geometry(d[2, :, :, :, 3]) === g
  b = 2 .* d .+ 1
  @test b isa Tomogram && parent(b) isa DeviceArray && Array(parent(b)) == 2 .* data .+ 1
  @test parent(similar(d)) isa DeviceArray && similar(d, Float32, (2, 3)) isa DeviceArray
  @test parent(map(x -> 2x, d)) isa DeviceArray && Array(parent(map(x -> 2x, d))) == 2 .* data
  fine = GridGeometry((8, 6, 4); spacing=(0.25, 0.5, 1.0), origin=(0.875, 1.75, 2.5), space=LPS())
  @test parent(similar(d, Float32, fine)) isa DeviceArray
  # resampling runs on the device and gives the same values as on the CPU
  r = resample(d, fine)
  @test parent(r) isa DeviceArray && Array(parent(r)) == parent(resample(img, fine))
  # also with one contrast before the grid, which the CPU samples without sharing voxels
  @test Array(parent(resample(d[1:1, :, :, :, :], fine))) == parent(resample(img[1:1, :, :, :, :], fine))
  # a grid of 5 index dimensions: the kernel also works with the 32 voxels around each position
  img5 = Tomogram(rand(Float32, 3, 3, 3, 3, 3), GridGeometry((3, 3, 3, 3, 3)))
  fine5 = GridGeometry((4, 3, 3, 4, 3); spacing=(0.7, 0.9, 0.8, 0.6, 0.85))
  @test Array(parent(resample(adapt(DeviceArray, img5), fine5))) ≈ parent(resample(img5, fine5))
  allowscalar(true)
end

@testitem "Tomogram: broadcasting checks space and grid" tags = [:images] begin
  g = GridGeometry((4, 3); spacing=(1.0, 1.0), space=LPS())
  a = Tomogram(rand(4, 3), g)
  # images on the same grid combine, the result keeps the grid
  @test geometry(a .+ Tomogram(rand(4, 3), g)) === g
  # another space or another grid of the same size is an error, not a silent choice of one geometry
  @test_throws ArgumentError a .+ Tomogram(rand(4, 3), GridGeometry((4, 3); space=RAS()))
  @test_throws ArgumentError a .+ Tomogram(rand(4, 3), GridGeometry((4, 3); origin=(0.5, 0.0), space=LPS()))
  b = similar(a)
  @test_throws ArgumentError b .= Tomogram(rand(4, 3), GridGeometry((4, 3); space=RAS()))
end

@testitem "Tomogram: construction and selections are inferred" tags = [:images] setup = [MPIImage] begin
  # the structure of a selection follows from the types of the indices, so the result type is known
  @inferred GridGeometry((4, 3, 2); spacing=(0.5, 1.0, 2.0), space=LPS())
  @inferred Tomogram(data, g; axes=Tomograms.namedaxes(img))
  @inferred Tomograms.griddims(img)
  @inferred g[:, 2, 1:2:2]
  @inferred img[2, :, :, 1, 3]
  @inferred img[2, :, 3, 1, 3]                # a 1D image along x
  @inferred img[:, 1, 1, 1, :]                # no grid dimension left: a plain array
  @inferred view(img, 1, :, :, :, 2)
  @inferred img[z=1, time=2:3]
  @inferred selectvalue(img; contrast="B", time=0.5)
  # the renumbered grid axes and the slice geometry
  s = img[2, :, 3, :, 3]
  @test Tomograms.namedaxes(s) == (x=GridAxis(1), z=GridAxis(2))
  @test geometry(s) == g[:, 3, :]
end

@testitem "Tomogram: indexing keeps the voxel size" tags = [:images] begin
  g = GridGeometry((4, 3, 2); spacing=(1.0, 1.0, 1.0), voxelsize=(1.0, 1.0, 3.0))
  img = Tomogram(rand(4, 3, 2), g)
  @test voxelsize(geometry(img[:, :, 1:1])) == [1, 1, 3]
  @test voxelsize(geometry(img[:, 2, :])) == [1, 3]
  @test voxelsize(geometry(view(img, 1:2:3, :, :))) == [1, 1, 3]
end
