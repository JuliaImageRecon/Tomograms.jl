# Array operations of Base on images: which give an image (every value at a known position), which
# give the plain array of the parent, and which throw because they would reorder an image in place.

@testsnippet OpImage begin
  using Statistics
  g = GridGeometry((4, 3); spacing=(1.0, 2.0), origin=(1.0, -1.0), space=LPS())
  data = reshape(Float64.(1:60), 4, 3, 5)
  times = NumericAxis(0.0:0.5:2.0; unit="s")
  img = Tomogram(data, g; dims=(x=GridAxis(1), y=GridAxis(2), time=times), meta=(note="op",))
  same(a, b) = a isa Tomogram && geometry(a) == geometry(b) && Tomograms.namedaxes(a) == Tomograms.namedaxes(b) &&
               meta(a) == meta(b)
end

@testitem "Operations: elementwise ones keep the image" tags = [:operations] setup = [OpImage] begin
  for r in (img + img, img - img, 2 * img, img * 2, img / 2, -img, float(img), real(img), conj(img), abs.(img),
            Float32.(img), convert(AbstractArray{Float32}, img), zero(img), fill!(similar(img), 1.0),
            copyto!(similar(img), img), map!(sqrt, similar(img), img))
    @test same(r, img)
  end
  @test parent(img - 2 * img) == -data && parent(convert(AbstractArray{Float32}, img)) == Float32.(data)
  # cumulative sums keep every value at its voxel or frame
  for d in (1, 3)
    @test same(cumsum(img; dims=d), img) && parent(cumsum(img; dims=d)) == cumsum(data; dims=d)
    @test same(accumulate(max, img; dims=d), img) && same(cumprod(img; dims=d), img)
  end
  line = Tomogram([3.0, 1.0, 2.0], GridGeometry((3,)))
  @test cumsum(line) isa Tomogram && parent(cumsum(line)) == [3.0, 4.0, 6.0] && cumprod(line) isa Tomogram
  # slices through view
  @test selectdim(img, 3, 2) isa Tomogram && parent(selectdim(img, 3, 2)) == data[:, :, 2]
  slices = collect(eachslice(img; dims=3))
  @test all(s -> s isa Tomogram && geometry(s) == g, slices) && parent(slices[4]) == data[:, :, 4]
end

@testitem "Operations: reductions" tags = [:operations] setup = [OpImage] begin
  # over a non-grid dimension: the grid stays, the dimension keeps size 1 with the plain index 1:1
  s = sum(img; dims=3)
  @test s isa Tomogram && size(s) == (4, 3, 1) && geometry(s) == g && parent(s) == sum(data; dims=3)
  @test axis(s, :time) == Base.OneTo(1) && meta(s) == meta(img)
  for f in (prod, maximum, minimum, mean)
    r = f(img; dims=3)
    @test r isa Tomogram && geometry(r) == g && parent(r) ≈ f(data; dims=3)
  end
  @test parent(extrema(img; dims=3)) == extrema(data; dims=3)
  @test parent(any(img .> 30; dims=3)) == any(data .> 30; dims=3) && parent(all(img .> 30; dims=3)) == all(data .> 30; dims=3)
  # over a grid dimension: a projection, one voxel at the center as large as the grid along that axis
  p = maximum(img; dims=1)
  @test size(p) == (1, 3, 5) && parent(p) == maximum(data; dims=1)
  pg = geometry(p)
  @test spacing(pg) == [4.0, 2.0] && voxelsize(pg) == [4.0, 2.0] && fov(pg) == fov(g)
  @test fov_center(pg) ≈ fov_center(g) && axis(p, :time) == times
  # several dimensions, as a tuple or a vector; the whole array gives a number
  mip = maximum(img; dims=(1, 2))
  @test size(geometry(mip)) == (1, 1) && fov(geometry(mip)) == fov(g) && maximum(img; dims=[1, 2]) == mip
  @test sum(img) == sum(data)
  # rotated grids and voxel sizes other than the spacing: the extent and the center are kept
  c, s2 = cosd(30), sind(30)
  rg = GridGeometry((4, 3); spacing=(1.0, 2.0), voxelsize=(1.0, 3.0), direction=[c -s2; s2 c])
  rimg = Tomogram(rand(4, 3), rg)
  rp = sum(rimg; dims=2)
  @test fov(geometry(rp)) ≈ fov(rg) && fov_center(geometry(rp)) ≈ fov_center(rg)
  # a segmentation reduces its labels into a plain image
  seg = Segmentation(Tomogram(UInt8[0 1; 2 0], GridGeometry((2, 2))), ["a", "b"])
  @test maximum(seg; dims=1) isa Tomogram && !(maximum(seg; dims=1) isa Segmentation)
end

@testitem "Operations: dropdims and rotations" tags = [:operations] setup = [OpImage] begin
  # dropdims is indexing with 1: after a reduction over time the 2D image on the grid
  d = dropdims(mean(img; dims=3); dims=3)
  @test d isa Tomogram && size(d) == (4, 3) && geometry(d) == g && parent(d) == dropdims(mean(data; dims=3); dims=3)
  @test_throws ArgumentError dropdims(img; dims=3)
  # a grid dimension of size 1 drops like an integer index: a 1D grid in the 2D space
  p = dropdims(img[x=2:2]; dims=1)
  @test geometry(p) == geometry(img[x=2]) && parent(p) == data[2, :, :]
  # rotations by 90 degrees reorder the array, every value keeps its position
  c, s2 = cosd(20), sind(20)
  im2 = Tomogram(reshape(Float64.(1:12), 4, 3), GridGeometry((4, 3); spacing=(1.0, 2.0), direction=[c -s2; s2 c]))
  for (f, k) in ((rotl90, 1), (rot180, 2), (rotr90, 3))
    r = f(im2)
    @test r isa Tomogram && parent(r) == f(parent(im2)) && rotl90(im2, k) == r
    # the array index of r in the order of the index axes of its geometry, its position, the voxel of im2 there
    gridindex(I) = map(d -> Tuple(I)[d], Tomograms.griddims(r))
    @test all(I -> im2[round.(Int, world_to_index(geometry(im2), index_to_world(geometry(r), gridindex(I))))...] == r[I],
              CartesianIndices(r))
  end
  # flipping a direction column leaves no -0.0 behind, so equal grids are equal
  @test all(x -> x === 0.0 || !iszero(x), Tomograms.direction(geometry(rotl90(Tomogram(ones(2, 3), GridGeometry((2, 3)))))))
  # segmentations keep their segments
  seg = Segmentation(Tomogram(UInt8[0 1 0; 2 0 0], GridGeometry((2, 3))), ["a", "b"])
  @test rotr90(seg) isa Segmentation && parent(segment(rotr90(seg), "b")) == rotr90(parent(segment(seg, "b")))
  @test dropdims(seg[1:1, :]; dims=1) isa Segmentation
end

@testitem "Operations: plain arrays where no grid fits" tags = [:operations] setup = [OpImage] begin
  im2 = img[time=1]
  for (r, expected) in ((reshape(img, 12, 5), reshape(data, 12, 5)), (vec(img), vec(data)), (Array(img), data),
                        (collect(img), data), (repeat(img, 2, 1, 1), repeat(data, 2, 1, 1)),
                        (cat(img, img; dims=3), cat(data, data; dims=3)), (hcat(im2, im2), hcat(data[:, :, 1], data[:, :, 1])),
                        (stack([im2, im2]), stack([data[:, :, 1], data[:, :, 1]])), (im2 * ones(3, 2), data[:, :, 1] * ones(3, 2)),
                        (img[[2, 1], :, :], data[[2, 1], :, :]), (img[data .> 30], data[data .> 30]))
    @test !(r isa Tomogram) && r == expected
  end
  # lazy wrappers keep the image as their parent
  @test parent(transpose(im2)) === im2 && parent(PermutedDimsArray(img, (3, 1, 2))) === img
  # circshift, sort and diff give the arrays they give for the parent
  for (r, expected) in ((circshift(img, (1, 0, 0)), circshift(data, (1, 0, 0))), (circshift(img, 1), circshift(data, 1)),
                        (sort(img; dims=3), sort(data; dims=3)), (diff(img; dims=1), diff(data; dims=1)),
                        (diff(img; dims=3), diff(data; dims=3)))
    @test !(r isa Tomogram) && r == expected
  end
  line = Tomogram([3.0, 1.0, 2.0], GridGeometry((3,)))
  @test sort(line) == [1.0, 2.0, 3.0] && !(sort(line) isa Tomogram) && diff(line) == [-2.0, 1.0]
end

@testitem "Operations: no reordering in place" tags = [:operations] setup = [OpImage] begin
  line = Tomogram([3.0, 1.0, 2.0], GridGeometry((3,)))
  for f in (() -> reverse!(copy(img); dims=1), () -> reverse!(copy(line)), () -> reverse!(copy(line), 2),
            () -> reverse!(copy(line), 1, 2), () -> sort!(copy(img); dims=3), () -> sort!(copy(line)),
            () -> circshift!(similar(img), img, (1, 0, 0)), () -> circshift!(similar(img), img, 1),
            () -> circshift!(copy(line), 1))
    @test_throws ArgumentError f()
  end
  @test occursin("parent(img)", (try reverse!(copy(img)) catch e; e end).msg)
  # on the parent they work as for any array
  c = copy(img)
  reverse!(parent(c); dims=1)
  @test parent(c) == reverse(data; dims=1)
end

@testitem "Operations: on other devices" tags = [:operations] setup = [OpImage] begin
  using JLArrays, Adapt
  d = adapt(JLArray, img)
  JLArrays.allowscalar(false)
  for r in (sum(d; dims=3), maximum(d; dims=1), cumsum(d; dims=3), accumulate(+, d; dims=1), rotl90(d[time=1]),
            dropdims(sum(d; dims=3); dims=3))
    @test r isa Tomogram && parent(r) isa JLArray
  end
  @test Array(parent(maximum(d; dims=1))) == maximum(data; dims=1)
  JLArrays.allowscalar(true)
end
