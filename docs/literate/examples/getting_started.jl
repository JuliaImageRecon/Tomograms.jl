# # Getting Started
#
# This page builds a grid, puts an image on it, selects parts of the image and resamples it onto a
# second, rotated grid. [Domains, Grids and Spaces](@ref) explains the conventions behind it.

using Tomograms, CairoMakie, ImagePhantoms
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## A grid
#
# A [`GridGeometry`](@ref) places voxels (in 2D: pixels) in a space. A *space* is the coordinate
# system the positions are given in. This grid has 64 × 48 pixels of 0.5 mm; lengths are plain
# numbers, here millimeters. The keyword `center` puts the center of the grid at `(0, 0)`. Without
# `space=`, the grid lies in [`DefaultSpace`](@ref):

g = GridGeometry((64, 48); spacing=(0.5, 0.5), center=(0, 0))

# The origin of the grid is the center of its first pixel. [`index_to_world`](@ref) gives the
# position of a pixel, [`world_to_index`](@ref) the (fractional) pixel at a position, and
# [`fov_center`](@ref) the center of the grid. The position `(0, 0)` lies halfway between pixels 32
# and 33 along the first axis and between pixels 24 and 25 along the second:

index_to_world(g, (1, 1)), fov_center(g), world_to_index(g, (0.0, 0.0))

# A geometry is indexed like an array. The result describes the selected pixels, each at its
# position:

right_half = g[33:64, :]
index_to_world(right_half, (1, 1)) == index_to_world(g, (33, 1))

# ## An image
#
# A [`Tomogram`](@ref) wraps an array with its geometry. Here the array comes from
# [ImagePhantoms.jl](https://github.com/JuliaImageRecon/ImagePhantoms.jl): `phantom(g, objects)`
# evaluates its objects at the center of every pixel of `g` and returns the image on `g`. The objects
# are a disk of radius 6 mm with value 1 and a bar of 4 × 18 mm with value 0.5:

objects = [circle((3.0, 0.0), 6.0, 1.0), rect((-8.0, 0.0), (4.0, 18.0), 0.0, 0.5)]
img = phantom(g, objects);

# Any array of the size of the grid works as well, for example values computed from the positions
# of the pixels: `Tomogram([f(index_to_world(g, (i, j))...) for i in 1:64, j in 1:48], g)`.

# Every dimension has a name; without names they are `x1, x2, ...`. The function that returns them,
# `dims`, is not exported, since DimensionalData.jl exports one of the same name:

dims(img)

# Selections keep the geometry: every selected pixel keeps its position. This selects the right
# half, with every second pixel along `x2`. The spacing along `x2` doubles:

part = img[33:64, 1:2:48];
index_to_world(geometry(part), (1, 1)) == index_to_world(g, (33, 1)), spacing(geometry(part))

# Selecting by name gives the same geometry as indexing the grid. Broadcasting keeps the geometry
# unchanged:

geometry(img[x1=33:64]) == right_half, geometry(2 .* img .+ 1) === g

# ## Resampling onto a rotated grid
#
# A second grid of 60 × 60 pixels of 0.4 mm, rotated by 30 degrees counterclockwise and centered at
# the same point. The columns of its direction matrix `D` are the unit vectors along its index axes
# 1 and 2:

c, s = cos(pi / 6), sin(pi / 6)
D = [c -s; s c]
h = GridGeometry((60, 60); spacing=(0.4, 0.4), center=(0, 0), direction=D)
rotated = resample(img, h; fillvalue=NaN);

# [`resample`](@ref) gives each pixel of the new grid the value of the image at its position. Here it
# uses multilinear interpolation. The corners of the rotated grid lie outside the image and get the
# `fillvalue`, `NaN`. The figure leaves them blank. All three panels use a gray scale from 0 to 1.
#
# * Left: the image and the outline of the rotated grid, in the coordinates of the space.
# * Middle: the resampled image in the same coordinates. Its stepped edge is made of the pixels of
#   the rotated grid.
# * Right: the resampled array, index 1 to the right and index 2 up. Here the content appears
#   rotated clockwise by 30 degrees.

fig = Figure(size=(1050, 380)) #hide
lim = ((-17, 17), (-17, 17)) #hide
ax = world_axis(fig, (1, 1); title="image and target grid", limits=lim) #hide
world_image!(ax, img; colorrange=(0, 1)) #hide
outline!(ax, h; color=:darkorange, linewidth=2) #hide
ax = world_axis(fig, (1, 2); title="resampled, in the space", limits=lim) #hide
world_image!(ax, rotated; colorrange=(0, 1)) #hide
ax = Axis(fig[1, 3]; aspect=DataAspect(), title="resampled, as an array", xlabel="index 1", ylabel="index 2") #hide
heatmap!(ax, parent(rotated); colormap=:grays, colorrange=(0, 1)) #hide
save("getting_started_resample.png", fig) #hide
nothing #hide
# ![An image, a rotated grid, and the image resampled onto it](getting_started_resample.png)

# [Explore a Tomographic Image](@ref) continues with a 3D image: slices, positions and measurements
# in millimeters, and a view along a tilted structure.
