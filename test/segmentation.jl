# Segmentations: label maps with named segments, layers for overlapping segments, selections,
# resampling and arrays of other devices.

@testsnippet SegData begin
  g = GridGeometry((4, 4); spacing=(1.0, 1.0))
  vessel = falses(4, 4); vessel[2:3, 2:3] .= true
  corner = falses(4, 4); corner[1, 1] = true
  hotspot = falses(4, 4); hotspot[3, 3] = true      # inside the vessel
end

@testitem "Segmentation: constructors and checks" tags = [:segmentation] setup = [SegData] begin
  labels = Tomogram(UInt8[0 1; 2 0], GridGeometry((2, 2)))
  seg = Segmentation(labels, ["a", "b"])
  @test seg isa AbstractSegmentation{UInt8,2} && seg isa AbstractTomogram
  @test [s.name for s in segments(seg)] == ["a", "b"] && all(s -> s.layer == 1, segments(seg))
  @test [s.value for s in segments(seg)] == [1, 2]
  @test Tomograms.labels(seg) === labels && parent(seg) === parent(labels)
  @test geometry(seg) === geometry(labels) && Tomograms.dims(seg) === Tomograms.dims(labels)
  @test seg == parent(labels) && seg[2, 1] == 0x02
  # labels outside 0:length(names)
  @test_throws ArgumentError Segmentation(labels, ["a"])
  @test_throws ArgumentError Segmentation(Tomogram(Int8[0 -1; 1 0], GridGeometry((2, 2))), ["a"])
  # names given for labels with layers
  layered = Tomogram(zeros(UInt8, 2, 2, 2), GridGeometry((2, 2)); dims=(x=GridAxis(1), y=GridAxis(2), layer=LayerAxis(2)))
  @test_throws ArgumentError Segmentation(layered, ["a"])
  # segments: unique names, unique (layer, value), values in 1:typemax, existing layers
  @test_throws ArgumentError Segmentation(labels, [Segment("a", 1, 1), Segment("a", 1, 2)])
  @test_throws ArgumentError Segmentation(labels, [Segment("a", 1, 1), Segment("b", 1, 1)])
  @test_throws ArgumentError Segmentation(labels, [Segment("a", 1, 0)])
  @test_throws ArgumentError Segmentation(labels, [Segment("a", 1, 256)])
  @test_throws ArgumentError Segmentation(labels, [Segment("a", 2, 1)])
  @test Segmentation(layered, [Segment("a", 1, 1), Segment("b", 2, 1)]) isa Segmentation
  # at most one layer dimension
  two = Tomogram(zeros(UInt8, 2, 2, 1, 1), GridGeometry((2, 2));
                  dims=(x=GridAxis(1), y=GridAxis(2), l1=LayerAxis(1), l2=LayerAxis(1)))
  @test_throws ArgumentError Segmentation(two, Segment[])
  # empty, with the label type as a parameter
  e = Segmentation(g)
  @test eltype(e) == UInt8 && all(iszero, e) && isempty(segments(e)) && geometry(e) === g
  @test eltype(Segmentation(g; eltype=UInt16)) == UInt16
  # metadata of any type per segment
  s = Segmentation(labels, [Segment("a", 1, 1, (color=:red,)), Segment("b", 1, 2, "notes")])
  @test segments(s)[1].meta == (color=:red,) && segments(s)[2].meta == "notes"
  @test repr(segments(s)[1]) == "Segment(\"a\", layer 1, value 1, (color = :red,))"
  @test repr(Segment("a", 2, 3)) == "Segment(\"a\", layer 2, value 3)"
  @test occursin("2 segments", summary(s)) && occursin("1 segment ", summary(Segmentation(labels, [Segment("a", 1, 1)])))
end

@testitem "Segmentation: segments and layers" tags = [:segmentation] setup = [SegData] begin
  seg = addsegment(Segmentation(g), vessel; name="vessel", meta=(color=:red,))
  seg = addsegment(seg, corner; name="corner")
  @test size(seg) == (4, 4) && [s.value for s in segments(seg)] == [1, 2]
  # an overlapping segment opens a layer, appended as a LayerAxis named layer
  seg = addsegment(seg, hotspot; name="hotspot")
  @test size(seg) == (4, 4, 2) && Tomograms.dims(seg).layer isa LayerAxis
  @test (segments(seg)[3].layer, segments(seg)[3].value) == (2, 1) && segments(seg)[1].meta == (color=:red,)
  for (name, m) in (("vessel", vessel), ("corner", corner), ("hotspot", hotspot))
    s = segment(seg, name)
    @test s isa Tomogram{Bool,2} && parent(s) == m && geometry(s) === g
  end
  # an Array, not a BitArray, which resample fills in one thread
  @test parent(segment(seg, "vessel")) isa Matrix{Bool}
  @test parent(resample(segment(seg, "vessel"), g)) == vessel
  # a segment that fits goes into the first layer with room; a third overlapping one into layer 3
  edge = falses(4, 4); edge[4, 4] = true
  seg2 = addsegment(seg, edge; name="edge")
  @test (segments(seg2)[4].layer, segments(seg2)[4].value) == (1, 3)
  inner = falses(4, 4); inner[2, 2] = true                     # in the vessel, not in the hotspot
  seg3 = addsegment(seg, inner; name="inner")
  @test (segments(seg3)[4].layer, segments(seg3)[4].value) == (2, 2)
  seg4 = addsegment(seg, vessel; name="vessel again")             # overlaps both layers
  @test size(seg4) == (4, 4, 3) && (segments(seg4)[4].layer, segments(seg4)[4].value) == (3, 1)
  @test parent(segment(seg4, "vessel again")) == vessel && parent(segment(seg4, "hotspot")) == hotspot
  # the original stays
  @test size(seg) == (4, 4, 2) && length(segments(seg)) == 3
  # errors: a name twice, a mask of the wrong size or grid, a missing segment
  @test_throws ArgumentError addsegment(seg, edge; name="vessel")
  @test_throws DimensionMismatch addsegment(seg, falses(4, 4, 2); name="x")
  @test_throws ArgumentError addsegment(seg, Tomogram(edge, GridGeometry((4, 4); spacing=(2.0, 2.0))); name="x")
  @test parent(segment(addsegment(seg, Tomogram(edge, g); name="x"), "x")) == edge
  @test_throws ArgumentError segment(seg, "liver")
  # removing clears the voxels of the segment only; layers stay
  r = removesegment(seg, "vessel")
  @test [s.name for s in segments(r)] == ["corner", "hotspot"] && size(r) == (4, 4, 2)
  @test count(parent(r)[:, :, 1] .!= 0) == 1 && parent(segment(r, "hotspot")) == hotspot
  @test length(segments(seg)) == 3 && parent(segment(seg, "vessel")) == vessel
  @test_throws ArgumentError removesegment(seg, "liver")
  # a full layer: 255 values in UInt8, the 256th segment goes into a new layer
  full = Segmentation(Tomogram(fill(0x00, 16, 16), GridGeometry((16, 16))), Segment[])
  onehot(k) = (m = falses(16, 16); m[k] = true; m)
  full = foldl((f, k) -> addsegment(f, onehot(k); name="s$k"), 1:256; init=full)
  @test size(full) == (16, 16, 2) && (segments(full)[end].layer, segments(full)[end].value) == (2, 1)
  # a dimension named layer that is no LayerAxis
  odd = Segmentation(Tomogram(zeros(UInt8, 4, 4, 1), g; dims=(x=GridAxis(1), y=GridAxis(2), layer=1:1)), Segment[])
  o = falses(4, 4, 1); o[1] = true
  odd = addsegment(odd, o; name="a")
  @test_throws ArgumentError addsegment(odd, o; name="b")
end

@testitem "Segmentation: other dimensions" tags = [:segmentation] setup = [SegData] begin
  # a segment over time: the same object in every frame, empty in some
  data = zeros(UInt8, 4, 4, 3)
  data[2, 2, 1] = 1; data[2, 3, 2] = 1
  seg = Segmentation(Tomogram(data, g; dims=(x=GridAxis(1), y=GridAxis(2), time=NumericAxis([0.0, 0.5, 1.0]; unit="s"))),
                     ["cell"])
  s = segment(seg, "cell")
  @test size(s) == (4, 4, 3) && count(parent(s)) == 2 && !any(parent(s)[:, :, 3])
  @test Tomograms.dims(s).time == [0.0, 0.5, 1.0]
  @test parent(segment(selectvalue(seg; time=0.5), "cell"))[2, 3]
  # a mask over time adds a layer behind the time dimension
  m = falses(4, 4, 3); m[2, 2, :] .= true
  seg2 = addsegment(seg, m; name="track")
  @test size(seg2) == (4, 4, 3, 2) && keys(Tomograms.dims(seg2)) == (:x, :y, :time, :layer)
  @test parent(segment(seg2, "track")) == m && parent(segment(seg2, "cell")) == parent(s)
  # a further layer with the layer dimension not last
  p = permutedims(seg2, (4, 1, 2, 3))
  @test p isa Segmentation && parent(segment(p, "track")) == m
  p3 = addsegment(p, m; name="track again")
  @test size(p3) == (3, 4, 4, 3) && parent(segment(p3, "track again")) == m
end

@testitem "Segmentation: selections" tags = [:segmentation] setup = [SegData] begin
  seg = addsegment(addsegment(addsegment(Segmentation(g), vessel; name="vessel"), corner; name="corner"),
                   hotspot; name="hotspot")
  # grid selections keep the segments
  sub = seg[2:3, :, :]
  @test sub isa Segmentation && length(segments(sub)) == 3 && geometry(sub) == geometry(seg)[2:3, :]
  @test parent(segment(sub, "vessel")) == vessel[2:3, :]
  @test seg[x1=2:3] isa Segmentation && seg[x1=2:3] == sub
  @test view(seg, :, 1:2, :) isa Segmentation
  # an integer on the layer dimension keeps the segments of that layer, in layer 1
  l2 = seg[layer=2]
  @test size(l2) == (4, 4) && [s.name for s in segments(l2)] == ["hotspot"] && segments(l2)[1].layer == 1
  @test parent(segment(l2, "hotspot")) == hotspot
  # a range renumbers the layers
  rev = seg[layer=2:-1:1]
  @test [(s.name, s.layer) for s in segments(rev)] == [("vessel", 2), ("corner", 2), ("hotspot", 1)]
  @test parent(segment(rev, "vessel")) == vessel
  @test parent(segment(reverse(seg; dims=3), "hotspot")) == hotspot
  # reversing a grid axis keeps the segments in place
  @test parent(segment(reverse(seg; dims=1), "corner")) == reverse(corner; dims=1)
  # no grid dimension left: a plain array
  @test seg[1, 1, :] == [0x02, 0x00]
  # copy and similar
  c = copy(seg)
  @test c isa Segmentation && c == seg && parent(c) !== parent(seg)
  @test !(similar(seg) isa Segmentation)
end

@testitem "Segmentation: broadcasting and resampling" tags = [:segmentation] setup = [SegData] begin
  seg = addsegment(addsegment(Segmentation(g), vessel; name="vessel"), hotspot; name="hotspot")
  # broadcasting gives plain images
  @test (seg .+ 1) isa Tomogram && !(seg .+ 1 isa Segmentation) && (seg .== 1) isa Tomogram{Bool}
  # resampling: nearest neighbor, the segments stay
  fine = GridGeometry((8, 8); spacing=(0.5, 0.5), origin=(-0.25, -0.25))
  r = resample(seg, fine)
  @test r isa Segmentation && segments(r) == segments(seg) && geometry(r) === fine
  @test parent(segment(r, "hotspot")) == repeat(hotspot; inner=(2, 2))
  @test parent(segment(r, "vessel")) == repeat(vessel; inner=(2, 2))
  @test resample(NearestResampler(), seg, fine) == r
  # outside the input: no segment
  shifted = GridGeometry((4, 4); spacing=(1.0, 1.0), origin=(2.0, 0.0))
  @test all(iszero, parent(resample(seg, shifted))[3:4, :, :])
  # a resampler of another package that does not keep integer labels gets a clear error
  struct Averaging <: AbstractResampler end
  @test_throws ArgumentError resample(Averaging(), seg, fine)
  @test occursin("integer labels", (try resample(Averaging(), seg, fine) catch e; e end).msg)
  # interpolation of labels is refused
  for rs in (LinearResampler(), BSplineResampler(1))
    @test !Tomograms.supports(rs, seg)
    @test_throws ArgumentError resample(rs, seg, fine)
  end
end

@testitem "Segmentation: arrays of other devices" tags = [:segmentation] setup = [SegData] begin
  using JLArrays, Adapt
  seg = addsegment(addsegment(Segmentation(g), vessel; name="vessel"), hotspot; name="hotspot")
  d = adapt(JLArray, seg)
  @test d isa Segmentation && parent(d) isa JLArray && segments(d) == segments(seg)
  JLArrays.allowscalar(false)
  s = segment(d, "hotspot")
  @test parent(s) isa JLArray && Array(parent(s)) == hotspot
  d2 = addsegment(d, adapt(JLArray, corner); name="corner")
  @test parent(d2) isa JLArray && Array(parent(segment(d2, "corner"))) == corner
  d3 = addsegment(d2, adapt(JLArray, vessel); name="vessel again")
  @test parent(d3) isa JLArray && size(d3) == (4, 4, 3)
  c3 = addsegment(addsegment(seg, corner; name="corner"), vessel; name="vessel again")
  @test Array(parent(removesegment(d3, "vessel"))) == parent(removesegment(c3, "vessel"))
  fine = GridGeometry((8, 8); spacing=(0.5, 0.5), origin=(-0.25, -0.25))
  @test Array(parent(resample(d, fine))) == parent(resample(seg, fine))
  lab = Tomogram(adapt(JLArray, UInt8[0 1; 1 0]), GridGeometry((2, 2)))
  @test Segmentation(lab, ["a"]) isa Segmentation
  JLArrays.allowscalar(true)
end

@testitem "Segmentation: inference" tags = [:segmentation] setup = [SegData] begin
  seg = addsegment(addsegment(Segmentation(g), vessel; name="vessel"), hotspot; name="hotspot")
  @inferred segment(seg, "hotspot")
  @inferred seg[:, :, 1]
  @inferred seg[1:2, :, :]
  flat = Segmentation(g)
  @inferred segment(addsegment(flat, vessel; name="v"), "v")
end
