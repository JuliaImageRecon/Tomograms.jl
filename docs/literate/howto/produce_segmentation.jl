# # Produce a Segmentation
#
# A segmentation algorithm returns labels or masks. This guide turns them into a
# [`Segmentation`](@ref): named segments on the grid of the segmented image. Each section starts
# from a different kind of output. [Segments and Layers](@ref) explains how the segments are stored.

using Tomograms, ImagePhantoms, ImageSegmentation

# ## From a label map
#
# Segmentation networks return one integer per voxel: 0 for the background and `k` for class `k`.
# The integers become a [`Tomogram`](@ref) on the grid of the segmented image. A vector of names
# gives segment `k` the name `names[k]`:

g = GridGeometry((48, 48); spacing=(1.0, 1.0), center=(0, 0))
classes = phantom(g, [circle((-10.0, 0.0), 8.0, 1.0), circle((10.0, 0.0), 8.0, 2.0)])  # stands for a network output
labels = Tomogram(UInt8.(parent(classes)), g)
seg = Segmentation(labels, ["kidney left", "kidney right"])
segments(seg)

# The labels must lie in `0:length(names)`; a label without a name throws an `ArgumentError`. Store
# labels in a small integer type: `UInt8` holds 255 segments per layer in one byte per voxel,
# `UInt16` 65535 in two. The labels may be any array, also on a GPU: the segmentation wraps the
# image as it is.
#
# ## From masks
#
# Thresholds, region growing and manual drawing give one mask per segment. [`addsegment`](@ref)
# adds a mask as a segment and returns a new segmentation; it starts from an empty segmentation on
# the grid:

img = phantom(g, [circle((0.0, 0.0), 15.0, 1.0), circle((5.0, 3.0), 4.0, 2.0)])
seg = Segmentation(g)
seg = addsegment(seg, img .> 0.5; name="vessel")
seg = addsegment(seg, img .> 2.5; name="hotspot")
segments(seg)

# The hotspot lies inside the vessel, so it went into a second layer. `addsegment` puts a segment
# into the first layer where none of its voxels is taken. Its value is the largest label of that
# layer plus 1. If no layer fits, it adds a layer. A mask must have the size of the segmentation
# without its layers, and a mask image must lie on its grid. A mask from another grid is resampled
# first:

fine = GridGeometry((96, 96); spacing=(0.5, 0.5), center=(0, 0))
drawn = phantom(fine, [circle((-12.0, -12.0), 3.0, 1.0)]) .> 0.5       # drawn on a finer image
seg = addsegment(seg, resample(drawn, g); name="marker")
segments(seg)[end]

# The marker overlaps the edge of the vessel, so it goes into layer 2, next to the hotspot.

# ## From ImageSegmentation.jl
#
# The algorithms of ImageSegmentation.jl work on plain arrays, without spacings or positions, and
# return a `SegmentedImage` whose labels partition the whole array: every pixel gets a label,
# also the background. Its `labels_map` becomes a segmentation on the grid of the segmented image,
# after the label of the background is set to 0. Seeded region growing on a noisy
# version of the image, with one seed in the hotspot, one in the vessel and one in the background:

noisy = parent(img) .+ [0.1 * sin(7i + 3j) for i in 1:48, j in 1:48]   # a fixed pattern as noise
seeds = [(CartesianIndex(29, 27), 1), (CartesianIndex(24, 15), 2), (CartesianIndex(2, 2), 3)]
grown = labels_map(seeded_region_growing(noisy, seeds))
regions = Tomogram(UInt8.(ifelse.(grown .== 3, 0, grown)), g)
seg_rg = Segmentation(regions, ["hotspot", "vessel without hotspot"])
[s.name => count(parent(segment(seg_rg, s.name))) for s in segments(seg_rg)]

# Region growing assigns every pixel to one region, so the vessel region excludes the hotspot; for
# the whole vessel, both masks are combined, or the vessel is added from its own mask.
#
# ## Metadata of a segment
#
# A segment carries any metadata in the keyword `meta`: a color for viewers, the algorithm, the
# model and its version, codes of a terminology. Tomograms never reads it, and the segments of one
# segmentation may carry metadata of different types:

seg = addsegment(seg, (img .> 0.5) .& (img .< 2.5); name="vessel without hotspot",
                 meta=(color=(0.2, 0.4, 0.8), algorithm=:automatic, method="threshold 0.5 to 2.5"))
segments(seg)[end].meta

# ## Over time
#
# An algorithm that segments every frame of a dynamic image gives labels with a time dimension. A
# segment is the same object in every frame. It may be empty in some frames:

times = NumericAxis([0.0, 0.5, 1.0]; unit="s")
moving = [phantom(g, [circle((-10.0 + 10t, 0.0), 5.0, 1.0)]) for t in times]
frames = Tomogram(UInt8.(stack(parent.(moving))), g; axes=(x=GridAxis(1), y=GridAxis(2), time=times))
cell = Segmentation(frames, ["cell"])
summary(segment(cell, "cell"))

# Masks over time are added the same way; they have the time dimension of the segmentation.
#
# ## With layers from a file
#
# Formats such as the `.seg.nrrd` files of 3D Slicer store overlapping segments in layers already,
# with the layer and the value of every segment in the header. The layers are a dimension of the
# labels, marked by a [`LayerAxis`](@ref), and every segment is a [`Segment`](@ref) with its name,
# layer and value:

stored = zeros(UInt8, 48, 48, 2)                 # as read from a file
stored[:, :, 1] .= parent(img) .> 0.5             # layer 1: the vessel, value 1
stored[:, :, 2] .= parent(img) .> 2.5             # layer 2: the hotspot, value 1
layered = Tomogram(stored, g; axes=(x=GridAxis(1), y=GridAxis(2), layer=LayerAxis(2)))
fromfile = Segmentation(layered, [Segment("vessel", 1, 1), Segment("hotspot", 2, 1)])
parent(segment(fromfile, "hotspot")) == parent(segment(seg, "hotspot"))

# Labels without a `Segment` stay in the array. `segment` and `segments` ignore them. `addsegment`
# treats their voxels as taken and numbers new segments after them.
#
# ## Checklist
#
# * The labels lie on the grid of the image that was segmented, with its geometry and space.
# * Labels are a small integer type, 0 for no segment.
# * Every label in use has a segment with a unique name.
# * Masks from other grids are resampled onto the grid of the segmentation before they are added.
# * What made a segment (algorithm, model, version, parameters) goes into its metadata.
#
# ## Limits
#
# * `Segmentation(geometry)` allocates its labels as an `Array`. For a GPU, build the labels there and
#   pass them to `Segmentation(labels, names)`, or move the segmentation with `adapt`.
# * `addsegment` and `removesegment` copy the labels on every call.
# * Masks resampled with nearest neighbor can lose thin parts on a coarser grid;
#   [Write a Resampler](@ref) shows a resampler that keeps them.
