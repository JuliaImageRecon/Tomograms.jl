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
