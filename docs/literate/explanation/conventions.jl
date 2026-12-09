# # Domains, Grids and Spaces
#
# This page explains where the values of an image lie: the grid that places voxels in space, the
# spaces and transforms that give positions their meaning, and the domain that adds the named
# dimensions of an image to its grid. [Wrap a Reconstruction in a Tomogram](@ref) applies these
# conventions. [Define a Space](@ref) and [Write a Resampler](@ref) show how to add spaces and
# resamplers. [Conventions of Formats and Packages](@ref) compares the conventions with DICOM and
# NIfTI.

using Tomograms, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## Grids
#
# A [`GridGeometry`](@ref) of `N` index dimensions places voxel `i` (1-based) at
#
# ```math
# x = o + D \, \operatorname{diag}(s) \, (i - 1)
# ```
#
# where `x` is a position in the coordinates of the grid's space, its world coordinates.
# [`index_to_world`](@ref) evaluates this formula, also for fractional indices, and
# [`world_to_index`](@ref) its inverse.
#
# * The **origin** ``o`` is the center of the first voxel, not a corner and not the center of the
#   grid.
# * The **spacing** ``s`` is the distance between neighboring voxel centers along each index axis,
#   positive. An axis with one voxel has no neighboring centers; there the spacing may also be 0
#   (see Voxel size below).
# * The **direction** ``D`` holds the unit directions of the index axes as columns, in world
#   coordinates. It is a `W × N` matrix; usually `W = N`, more for a slice (below). Its columns are
#   orthonormal: a grid can be rotated or reflected, never sheared or scaled. A grid whose index
#   axis 1 runs along `-x` has a direction column `(-1, 0)`, never a negative spacing.
#
# Lengths are plain numbers in one unit for all geometries, millimeters by convention. A grid
# without the keyword `space` lies in [`DefaultSpace`](@ref) (see Spaces below).
#
# The figure shows a grid of 6 × 4 pixels of 1 mm × 1.5 mm, rotated by 20 degrees: the tilted gray
# lines are the pixel edges, the dots the pixel centers, the orange dot the origin, and the arrows
# the two direction columns, each drawn two pixel spacings long. The purple pixel shows the voxel
# size (next section).

c, s = cos(deg2rad(20)), sin(deg2rad(20))
g = GridGeometry((6, 4); spacing=(1.0, 1.5), origin=(1.0, 0.5), direction=[c -s; s c])
fig = grid_figure(g) #hide
save("conventions_grid.png", fig) #hide
nothing #hide
# ![A rotated grid with its origin and direction](conventions_grid.png)

# Derived quantities are computed by functions: [`affine`](@ref) (the matrix of the formula in
# homogeneous coordinates), [`fov`](@ref) (the extent along each index axis, from edge to edge; see
# Voxel size) and [`fov_center`](@ref).
#
# ## Voxel size
#
# The spacing places the voxel centers; the **voxel size** ``v`` ([`voxelsize`](@ref)) is the
# extent, along each index axis, of the region a voxel stands for. By default it is the spacing: the
# voxels touch, without gaps or overlap, as in the figure above. The keyword `voxelsize` sets a
# different one, for example for slices thicker than their spacing (they overlap) or thinner (with
# gaps between them):
stack = GridGeometry((64, 64, 20); spacing=(0.5, 0.5, 1.0), voxelsize=(0.5, 0.5, 2.0))
spacing(stack), voxelsize(stack), fov(stack)

# The voxel size sets the outer boundary of the grid, not the positions of its voxels. Along an
# index axis with ``n`` voxels:
#
# * [`fov`](@ref) is ``s \, (n - 1) + v``, from the outer edge of the first voxel to the outer edge
#   of the last; with ``v = s`` this is ``s \, n``.
# * `x in g` accepts positions up to ``v / 2`` beyond the outermost voxel centers. It checks only
#   this outer boundary, so positions in gaps between voxels count as inside.
# * [`isapprox`](@ref Base.isapprox(::GridGeometry, ::GridGeometry)) compares voxel sizes;
#   selections (see Selections below) keep them, and [`transform_geometry`](@ref) multiplies them by the
#   length a transform gives each direction column.
# * [`index_to_world`](@ref), [`world_to_index`](@ref), [`fov_center`](@ref) and
#   [`axiscoords`](@ref) do not use it. Resamplers may (see Resampling below).
#
# On an axis with one voxel, such as a single slice, the spacing moves no voxel center, but it is
# still the default of the voxel size. Spacing and voxel size may be 0 on such an axis:
#
# * `world_to_index` gives the index 1 along an axis with spacing 0, wherever the position lies;
#   with a positive spacing, a position off the slice center gets a fractional index there.
# * `fov` and `in` throw if a voxel size is 0, since they need the extent of the voxels.
single = GridGeometry((64, 64, 1); spacing=(0.5, 0.5, 0.0), origin=(0.0, 0.0, 5.0))
world_to_index(single, (1.0, 2.0, 8.0)), voxelsize(single)

# ## Spaces
#
# A position is a list of numbers. The numbers mean something only in a coordinate system, such as
# that of a CT scanner, an MPI scanner or a patient. Tomograms calls a coordinate system a space.
# [`LPS`](@ref) is the patient space of DICOM: `+x` points to the patient's left, `+y` to the back,
# `+z` to the head. [`RAS`](@ref) flips `x` and `y`. A grid without the keyword `space` lies in
# [`DefaultSpace`](@ref), which equals only itself.
#
# Two grids with the same numbers in different spaces describe different voxels, so
# [`isapprox`](@ref Base.isapprox(::GridGeometry, ::GridGeometry)) returns `false` for them and
# [`resample`](@ref) refuses to combine them without a transform between the spaces. Conversely, the
# same voxels have different numbers in different spaces. [`transform_geometry`](@ref) writes the
# same voxels in another space, and nothing moves; from LPS to RAS, the first two coordinates
# change sign:

t = transform_between(LPS(), RAS())
lps = GridGeometry((4, 4, 2); origin=(10.0, 20.0, 30.0), space=LPS())
ras = transform_geometry(lps, t)
Tomograms.origin(ras), index_to_world(ras, (4, 1, 1)) == t(index_to_world(lps, (4, 1, 1)))

# A space holds no numbers about other spaces; how two spaces relate is the job of transforms.
# Spaces are types, so packages define their own ([Define a Space](@ref)), and they are part of the
# types of geometries and transforms.
#
# ## Transforms
#
# A transform maps positions from its [`source`](@ref) space to its [`target`](@ref) space. The
# transform of this package is [`AffineTransform`](@ref), `x -> A x + b`; `inv(t)` reverses it. The
# relations between spaces come from three places:
#
# * conventions that hold without data, such as LPS and RAS ([`transform_between`](@ref));
# * acquisition metadata, such as the position of the bed (methods of `transform_between` in the
#   packages that read the metadata);
# * registration or calibration between scanners, computed by other packages.
#
# `Tomograms.compose(t2, t1)`, also written `t2 ∘ t1`, applies `t1`, then `t2`, and checks that
# `target(t1) == source(t2)`. Resampling needs the transform from the output space to the input
# space (next section).
#
# A [`TransformSeries`](@ref) holds one transform per entry of an image dimension, such as one per
# frame. An object that moves through a scanner gives an example. The scanner images the same region
# in every frame, so the frames share one grid in the space of the scanner. In each frame this region
# lies at a different place in the object, so each frame has its own transform from the scanner into
# the space of the object. To place the frames on a grid in the object, [`resample`](@ref) takes the
# inverse series, from the object to the scanner. [Place the Frames of a Moving Object](@ref) shows
# this.
#
# ## Resampling
#
# [`resample`](@ref) computes, for every voxel of the output grid, where to read in the input:
# output index → position in the output space → (transform) → position in the input space →
# fractional input index. The whole chain is one affine map from output to input indices
# ([`Tomograms.IndexMap`](@ref)), computed once. Each output voxel gets exactly one value. The
# opposite, sending every input voxel to the output, leaves some output voxels without a value or
# gives some several, as soon as the grids differ in spacing or orientation.
#
# Resampling therefore needs the transform from the output space to the input space. In
# registration terms, the output is the grid of the fixed image and the input is the moving image.
#
# A resampler decides how to read the input at these positions. It receives the input image and may
# use its [`voxelsize`](@ref), for example to average over the thickness of a slice. Without a
# resampler, `resample` chooses one by the element type: nearest neighbor for integer and `Bool`
# images such as label maps and masks, and multilinear interpolation for all other element types.
# An explicit `LinearResampler` on integer data returns `Float32`.
#
# The resamplers of this package interpolate between the voxel centers of the input and read it up
# to half a spacing beyond its outermost voxel centers: there they take the value at the edge, and
# farther out they write the keyword `fillvalue` (default zero). They do not use the voxel size:
# every output voxel gets the value at its center, and a slice is read half a spacing to each side,
# whatever its thickness. So they refuse input images with a spacing of 0.
#
# ## Domains
#
# A grid places the voxels of an image in space, but an image may have further dimensions, such as
# time, contrast, echo or coil. An image is an array of values together with a description of where
# each value lies: at which position in space, at which time, for which contrast. The description
# without the values is the domain of the image. A [`Tomogram`](@ref) is data on an
# [`ImageDomain`](@ref), with metadata:
#
# ```
# Tomogram = data + domain + meta
# ```
#
# An image domain is a [`GridGeometry`](@ref) with a named description of every dimension, in
# memory order. MPI reconstructions, for example, have the dimensions (contrast, x, y, z, time):

grid = GridGeometry((40, 40, 20); spacing=(1.0, 1.0, 2.0))
d = ImageDomain(grid; axes=(contrast=CategoricalAxis(["tracer A", "tracer B"]),
                         x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                         time=NumericAxis(0.0:0.5:4.5; unit="s")))

# The domain knows its size without any data:

size(d)

# So a domain can be passed around, compared and checked before the data exists. A reconstruction
# can state the domain of its result before it solves, and `similar` allocates an image on it, on
# the CPU or on a GPU array type:

img = similar(Array{Float32}, d)
summary(img)

# The checks of the description run once, when the domain is built: every index axis of the
# geometry appears once, and every other dimension is described by a vector. An image on the domain
# only checks that its data has the domain's size. [`Tomograms.domain`](@ref) gives the domain of an
# image, and an image built on it shares it:

Tomograms.domain(img) === d

# ## Dimensions and axes
#
# A domain is a product of factors, one per dimension: a voxel of the image above is a pair of
# contrast and voxel of the grid and time. Two words name the two sides of this product:
#
# * A **dimension** is a slot of the product, named and in memory order. [`dims`](@ref) gives the
#   names.
# * An **axis** is what fills a slot: the indices of the dimension and what they mean.
#   [`axis`](@ref Tomograms.axis) gives the axis of one dimension, by name or by position.

dims(d)

#-

axis(d, :time)

# There are two kinds of axes.
#
# * A **grid axis**, [`GridAxis`](@ref)`(k)`, is index axis `k` of the geometry. It holds no
#   coordinates of its own: the grid dimensions share one map from indices to positions, the
#   geometry, and its direction may mix the index axes. A rotated grid has no x coordinate per
#   index along its first dimension; only all grid indices together give a position. So a grid
#   axis only says which index axis of the geometry it is.
# * Every **other axis** is a vector with one value per index: coordinates with a unit
#   ([`NumericAxis`](@ref)), labels ([`CategoricalAxis`](@ref)), or any `AbstractVector`. Its length
#   is the size of the dimension.

axis(d, :y), axis(d, 1)

# Grid dimensions may sit anywhere among the others and in any order. The default domain of a
# geometry has only the grid dimensions, named `x1, x2, ...`:

dims(ImageDomain(grid))

# `Base.axes` keeps its meaning from Julia's arrays, the index ranges of the dimensions, for domains
# and images alike:

axes(d)

# ## Selections, permutations and reductions
#
# ### Selections of a grid
#
# Indexing a geometry like an array selects voxels and keeps their positions: a range moves the
# origin to its first voxel and multiplies the spacing by the size of its step; a negative step (a
# reversed range) flips the direction column. The voxel size stays: every second slice of a stack has
# twice the spacing and the same thickness, so slices that touched before have gaps between them.
#
# An integer drops the dimension together with its spacing and voxel size, and the result stays in
# the space of the full grid: a slice of a 3D volume is a 2D grid in a 3D space, whose direction is a
# 3 × 2 matrix. A range such as `3:3` instead keeps the slice as a 3D grid of one voxel along that
# axis, with its voxel size. The pixels of a slice keep their 3D positions, here in a rotated volume:

volume = GridGeometry((8, 8, 4); spacing=(1.0, 1.0, 2.0), direction=[c -s 0; s c 0; 0 0 1])
slice = volume[:, :, 3]
size(Tomograms.direction(slice)), index_to_world(slice, (2, 5)) == index_to_world(volume, (2, 5, 3))

# ### Selections of a domain
#
# What an operation does to an image's data, it does to the domain, so the domain of a result is
# known from the domain of the input. Indexing with integers drops a dimension, indexing with ranges
# keeps it on the selected part. On a grid dimension the geometry is selected as above: a range gives
# a smaller grid, an integer a slice that keeps its position in space. Indexing by name works as for
# images:

d[z=10, time=1:5]

# The domain of a selection is the selection of the domain:

Tomograms.domain(img[z=10, time=1:5]) == d[z=10, time=1:5]

# A domain keeps at least one grid dimension; a selection of a single voxel is a plain value of the
# image, not an image. Integers and ranges always select by index; values are selected with
# [`selectvalue`](@ref), so that an integer coordinate such as coil `3` is never confused with the
# third index.
#
# ### Permutations and reductions
#
# `permutedims` reorders the dimensions and keeps the geometry, since every grid axis names its
# index axis. `reverse` reverses the indices of a dimension, and on a grid dimension the geometry
# with it:

dims(permutedims(d, (5, 1, 2, 3, 4)))

# Functions of Base take dimensions by position. [`dimnum`](@ref) gives the position of a name:

dimnum(d, :time), dimnum(d, (:x, :y))

# A reduction such as `sum(img; dims=dimnum(img, :time))` keeps the dimension with length 1. A
# reduced grid dimension becomes one voxel at the center of the grid, a reduced non-grid dimension
# gets the index `1:1`, since the values it summarized no longer belong to it:

axis(sum(img; dims=dimnum(img, :time)), :time)

# ## Broadcasting compares domains
#
# Images broadcast together if their domains agree: the same names, the same grid axes, and the
# same lengths of the other dimensions, where a length of 1 broadcasts against any length. The
# values of a non-grid axis may differ, so two echo series with different echo times can be
# subtracted. Other names or other grid axes throw an `ArgumentError`, other lengths a
# `DimensionMismatch`. The result has the domain of the first image.
#
# Which array operations keep the domain, and which give a plain array, is listed under
# [Image operations](@ref).

# ## Other domains
#
# [`Tomograms.AbstractDomain`](@ref) is the supertype of domains. An image domain describes data on
# a grid in space; other packages define the domains of their own data, such as the measured data of
# a scanner, whose dimensions are frequencies, coils or projection angles. With
# [`Tomograms.domain`](@ref) as the common accessor, code that relates measured data to an image,
# such as the operator of a reconstruction, can ask both for their domains.
