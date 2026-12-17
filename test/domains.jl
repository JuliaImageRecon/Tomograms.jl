@testsnippet MPIDomain begin
  # (contrast, x, y, z, time) with the grid dimensions in the middle, as MPI reconstructions have
  g = GridGeometry((4, 3, 2); spacing=(0.5, 1.0, 2.0), origin=(1.0, 2.0, 3.0), space=LPS())
  D = (contrast=CategoricalAxis(["A", "B"]), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
       time=NumericAxis(0.0:0.25:1.0; unit="s"))
  dom = ImageDomain(g; axes=D)
end

@testitem "ImageDomain: construction and size" tags = [:domains] setup = [MPIDomain] begin
  @test dom isa Tomograms.AbstractDomain
  @test size(dom) == (2, 4, 3, 2, 5) && ndims(dom) == 5 && length(dom) == 240
  @test size(dom, 4) == 2 && axes(dom) == map(Base.OneTo, (2, 4, 3, 2, 5))
  @test geometry(dom) === g && Tomograms.namedaxes(dom) === D && space(dom) == LPS()
  @test Tomograms.griddims(dom) == (2, 3, 4)
  # default: only the grid axes
  d0 = ImageDomain(g)
  @test dims(d0) == (:x1, :x2, :x3) && size(d0) == (4, 3, 2)
  # the checks of the axes run in the constructor
  @test_throws ArgumentError ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(1), z=GridAxis(3)))
  @test_throws ArgumentError ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2)))
  @test_throws ArgumentError ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), t=nothing))
  @test_throws ArgumentError ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), t=2.0))
  @test sprint(show, dom) == "ImageDomain(2×4×3×2×5 in LPS with dims contrast, x, y, z, time)"
end

@testitem "ImageDomain: equality" tags = [:domains] setup = [MPIDomain] begin
  same = ImageDomain(g; axes=(contrast=CategoricalAxis(["A", "B"]), x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                              time=NumericAxis(collect(0.0:0.25:1.0); unit="s")))
  @test same == dom && isequal(same, dom) && hash(same) == hash(dom)
  @test dom != ImageDomain(g; axes=merge(D, (time=1:5,)))
  shifted = ImageDomain(GridGeometry((4, 3, 2); spacing=(0.5, 1.0, 2.0), origin=(1.0, 2.0, 3.0 + 1e-12), space=LPS());
                        axes=D)
  @test shifted != dom && shifted ≈ dom
  @test !(ImageDomain(g) ≈ dom)
end

@testitem "ImageDomain: selections" tags = [:domains] setup = [MPIDomain] begin
  # like indexing an image: integers drop a dimension, ranges keep it on the selected part of the grid
  s = dom[1, 2:3, :, 2, 1:3]
  @test size(s) == (2, 3, 3) && dims(s) == (:x, :y, :time)
  @test axis(s, :time) == [0.0, 0.25, 0.5] && Tomograms.unit(axis(s, :time)) == "s"
  @test geometry(s) == geometry(Tomogram(zeros(2, 4, 3, 2, 5), dom)[1, 2:3, :, 2, 1:3])
  # by name
  @test dom[contrast=1, x=2:3, z=2, time=1:3] == s
  @test dom[] === dom
  @test_throws ArgumentError dom[echo=1]
  # a domain keeps a grid dimension, and the indices lie within it
  @test_throws ArgumentError dom[1, 1, 1, 1, 1]
  @test_throws BoundsError dom[3, :, :, :, :]
  @test_throws ArgumentError dom[1, :, :]
end

@testitem "ImageDomain: permutedims and reverse" tags = [:domains] setup = [MPIDomain] begin
  p = permutedims(dom, (5, 4, 3, 2, 1))
  @test dims(p) == (:time, :z, :y, :x, :contrast) && size(p) == (5, 2, 3, 4, 2)
  @test geometry(p) === g
  @test_throws ArgumentError permutedims(dom, (1, 1, 2, 3, 4))
  @test_throws ArgumentError permutedims(dom, (1, 2, 3))
  r = reverse(dom; dims=5)
  @test axis(r, :time) == [1.0, 0.75, 0.5, 0.25, 0.0]
  img = Tomogram(zeros(2, 4, 3, 2, 5), dom)
  @test Tomograms.domain(reverse(img; dims=(2, 5))) == reverse(dom; dims=(2, 5))
  @test Tomograms.domain(permutedims(img, (5, 4, 3, 2, 1))) == p
end

@testitem "Names and axes of the dimensions" tags = [:domains] setup = [MPIDomain] begin
  img = Tomogram(zeros(2, 4, 3, 2, 5), dom)
  for x in (dom, img)
    @test dims(x) == (:contrast, :x, :y, :z, :time)
    @test axis(x, :time) === D.time && axis(x, 5) === D.time && axis(x, :y) == GridAxis(2)
    @test_throws ArgumentError axis(x, :echo)
    @test_throws ArgumentError axis(x, 6)
    @test_throws ArgumentError axis(x, 0)
  end
  @test dims(img[contrast=1, z=2]) == (:x, :y, :time)
  @test axis(img[time=2:3], :time) == [0.25, 0.5]
end

@testitem "Tomogram on a domain" tags = [:domains] setup = [MPIDomain] begin
  data = rand(Float32, 2, 4, 3, 2, 5)
  img = Tomogram(data, dom; meta=(note="test",))
  @test Tomograms.domain(img) === dom && parent(img) === data
  @test geometry(img) === g && Tomograms.namedaxes(img) === D && meta(img) == (note="test",)
  @test img == Tomogram(data, g; axes=D, meta=(note="test",))
  # the image only checks the size
  @test_throws DimensionMismatch Tomogram(rand(2, 4, 3, 2, 4), dom)
  @test_throws DimensionMismatch Tomogram(rand(2, 4, 3, 2), dom)
  # the domain of a selection is the selection of the domain
  @test Tomograms.domain(img[contrast=2, time=2:3]) == dom[contrast=2, time=2:3]
  @test Tomograms.domain(view(img, 1, :, :, 1, :)) == dom[1, :, :, 1, :]
  # metadata replaced without copying
  m = withmeta(img, (other=1,))
  @test meta(m) == (other=1,) && parent(m) === data && Tomograms.domain(m) === dom
  # reductions: a reduced grid dimension is one voxel, a reduced non-grid dimension has the index 1:1
  r = sum(img; dims=(3, 5))
  @test size(Tomograms.domain(r)) == (2, 4, 1, 2, 1) && axis(r, :time) == 1:1
end

@testitem "Allocation on a domain" tags = [:domains, :gpu] setup = [MPIDomain, Device] begin
  img = similar(Array{Float32}, dom)
  @test img isa Tomogram{Float32,5} && parent(img) isa Array{Float32,5}
  @test Tomograms.domain(img) === dom && meta(img) == NamedTuple()
  gimg = similar(DeviceArray{Float32}, dom)
  @test parent(gimg) isa DeviceArray{Float32,5} && size(gimg) == size(dom)
end

@testitem "Broadcasting checks the axes" tags = [:domains] begin
  g = GridGeometry((4, 3))
  a = Tomogram(rand(4, 3, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), echo=NumericAxis([1.0, 2.0]; unit="ms")))
  # other values on a non-grid axis: still broadcast (two echo series)
  b = Tomogram(rand(4, 3, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), echo=NumericAxis([1.5, 3.0]; unit="ms")))
  @test (a .- b) isa Tomogram && Tomograms.namedaxes(a .- b) == Tomograms.namedaxes(a)
  # a reduced dimension of length 1 broadcasts against the full one
  @test (a .- sum(a; dims=3)) isa Tomogram
  # other names, other grid axes, or other lengths do not
  @test_throws ArgumentError a .+ Tomogram(rand(4, 3, 2), g; axes=(x=GridAxis(1), y=GridAxis(2), time=1:2))
  sq = GridGeometry((4, 4))
  @test_throws ArgumentError Tomogram(rand(4, 4), sq; axes=(x=GridAxis(1), y=GridAxis(2))) .+
                             Tomogram(rand(4, 4), sq; axes=(x=GridAxis(2), y=GridAxis(1)))
  c = Tomogram(rand(4, 3, 3), g; axes=(x=GridAxis(1), y=GridAxis(2), echo=1:3))
  @test_throws DimensionMismatch a .+ c
end

@testitem "Positions of the dimensions" tags = [:domains] setup = [MPIDomain] begin
  img = Tomogram(zeros(2, 4, 3, 2, 5), dom)
  for x in (dom, img)
    @test dimnum(x, :time) == 5 && dimnum(x, :contrast) == 1
    @test dimnum(x, (:x, :z)) == (2, 4)
    @test_throws ArgumentError dimnum(x, :echo)
  end
  @test size(sum(img; dims=dimnum(img, :time))) == (2, 4, 3, 2, 1)
end
