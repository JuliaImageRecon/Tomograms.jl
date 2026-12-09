# # Segments and Layers
#
# This page explains how a [`Segmentation`](@ref) stores regions of a grid, and how indexing and
# resampling treat it. [Domains, Grids and Spaces](@ref) explains the grids themselves.
# [Measure a Tracer in Segmented Organs](@ref) and [Produce a Segmentation](@ref) show segmentations
# in use.

using Tomograms, CairoMakie, ImagePhantoms
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## Segments are voxels of a grid
#
# A segment is a named group of voxels, for example the voxels of an organ. It is defined by voxel
# positions, not by image values. So one segment selects voxels in every image on the same grid:
# every frame of a reconstruction, a second reconstruction, or the phantom it was simulated from.
#
# A segmentation stores its segments as a label map: an array of integers on the grid, one per
# voxel. A segment is the set of voxels whose label is its value. Voxels with the label 0 belong to
# no segment. A label map of `UInt8` takes one byte per voxel, a quarter of a `Float32` image, and
# holds up to 255 segments.
#
# An image of 32 × 32 pixels of 1 mm with a vessel and, inside it, a spot of higher concentration:

g = GridGeometry((32, 32); spacing=(1.0, 1.0), center=(0, 0))
img = phantom(g, [circle((0.0, 0.0), 10.0, 1.0), circle((3.0, 2.0), 3.0, 2.0)])
summary(img)

# Thresholds turn the image into masks, and [`addsegment`](@ref) turns the masks into named
# segments. It starts from an empty segmentation on the grid of the image and returns a new
# segmentation each time:

seg = Segmentation(g)
seg = addsegment(seg, img .> 0.5; name="vessel")
seg = addsegment(seg, img .> 2.5; name="hotspot", meta=(color=:orange,))
summary(seg)

# ## Layers
#
# A label map holds one label per voxel, so it cannot put a voxel into two segments. The hotspot
# lies inside the vessel, so [`addsegment`](@ref) puts it into a second label map over the same
# grid, a layer. The layers are a dimension of the segmentation, marked by a [`LayerAxis`](@ref).
# Each [`Segment`](@ref) records its layer and its value there:

segments(seg)

# `addsegment` puts a segment into the first layer where none of its voxels is taken. Its value is
# the largest label of that layer plus 1. If no layer fits, it adds a layer. A segmentation whose
# segments do not overlap, such as a label map with one label per voxel, has a single layer and no
# layer dimension.
#
# The figure shows the image (values 0, 1 and 3) and the two layers. The vessel is value 1 in layer
# 1. The hotspot is value 1 in layer 2, and it covers voxels that also belong to the vessel.

fig = Figure(size=(820, 300)) #hide
lim = ((-16, 16), (-16, 16)) #hide
ax = world_axis(fig, (1, 1); title="image", limits=lim) #hide
world_image!(ax, img; colormap=:inferno, colorrange=(0, 3)) #hide
ax = world_axis(fig, (1, 2); title="layer 1: vessel = 1", limits=lim, ylabel="") #hide
world_image!(ax, seg[layer=1]; colormap=[:black, :steelblue], colorrange=(0, 1)) #hide
ax = world_axis(fig, (1, 3); title="layer 2: hotspot = 1", limits=lim, ylabel="") #hide
world_image!(ax, seg[layer=2]; colormap=[:black, :darkorange], colorrange=(0, 1)) #hide
save("segmentation_layers.png", fig) #hide
nothing #hide
# ![The image, and the two layers of its segmentation](segmentation_layers.png)

# ## Masks and statistics
#
# [`segment`](@ref) gives a segment as a mask, an image of `Bool` on the same grid. It selects
# voxels of any image on that grid, here the mean value in each segment:

mean_in(name) = sum(parent(img)[parent(segment(seg, name))]) / count(parent(segment(seg, name)))
mean_in("vessel"), mean_in("hotspot")

# ## A segmentation is an image of labels
#
# A segmentation is an [`AbstractTomogram`](@ref) of its labels: it has the geometry and the
# dimensions of its label maps, and `parent` gives the array, on whatever device it lives. Indexing
# selects voxels and keeps the segments; an integer on the layer dimension keeps the segments of
# that layer. Other non-grid dimensions, such as time, are allowed: a segment is then the same
# object in every frame, and its mask has a frame per time.
#
# [`resample`](@ref) brings a segmentation onto another grid with [`NearestResampler`](@ref), and
# the segments stay: every output voxel takes the label at its center, and voxels outside the input
# get the label 0. Interpolating resamplers refuse segmentations, since labels between 1 and 2 have
# no meaning.
#
# Nearest neighbor can drop thin parts of a segment on a coarser grid. To keep them, resample the
# segment's mask (`segment(seg, name)`) with a resampler like the one in [Write a Resampler](@ref),
# then add it with `addsegment`. Here the hotspot covers 2 pixels of 4 mm on the coarse grid:

coarse = GridGeometry((8, 8); spacing=(4.0, 4.0), center=(0, 0))
on_coarse = resample(seg, coarse)
summary(on_coarse), count(parent(segment(on_coarse, "hotspot")))

# Broadcasting, `map` and reductions on a segmentation give a plain image, because labels are not
# quantities to compute with. Comparing labels, `seg .== 1`, gives a `Bool` image of the voxels
# labeled 1 in each layer.
