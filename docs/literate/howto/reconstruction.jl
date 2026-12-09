# # Wrap a Reconstruction in a Tomogram
#
# A reconstruction ends with an array. This guide wraps it in a [`Tomogram`](@ref). The image then
# knows the positions of its voxels, the names of its dimensions and its metadata. The examples are
# an oblique MRI volume with echoes and coils, and an MPI time series with contrasts.
# [Domains, Grids and Spaces](@ref) explains the conventions.

using Tomograms

# ## What a scanner reports
#
# Scanner metadata usually describes the reconstructed volume by its field of view, its matrix
# size, the position of its center and the directions of its axes. A [`GridGeometry`](@ref) needs
# the spacing, the directions, and either the center of the grid (`center`) or the center of the
# first voxel (`origin`):
#
# * spacing = field of view ./ matrix size, when the voxels touch. The field of view spans from the
#   outer edge of the first voxel to the outer edge of the last.
# * Slices with gaps or overlap: the spacing is the distance between slice centers. Pass the slice
#   thickness as `voxelsize`.
# * A single slice: set its spacing to the slice thickness, which also gives it that voxel size.
# * The center of the volume goes into the keyword `center`.
#
# ## MRI: an oblique volume
#
# An MRI reconstruction of 64 × 64 × 8 voxels over a field of view of 220 × 220 × 40 mm, three
# echoes and four receive coils. The volume is rotated by 20 degrees about the `z` axis of the
# patient space [`LPS`](@ref); its read, phase and slice directions are the columns of `D`:

matrix = (64, 64, 8)
extent = (220.0, 220.0, 40.0)
center = [10.0, -5.0, 30.0]
dir_read, dir_phase, dir_slice = [cosd(20), sind(20), 0.0], [-sind(20), cosd(20), 0.0], [0.0, 0.0, 1.0]
D = hcat(dir_read, dir_phase, dir_slice)
voxel = extent ./ matrix
g = GridGeometry(matrix; spacing=voxel, center=Tuple(center), direction=D, space=LPS())

# The center of the grid is where the scanner put it:

fov_center(g) ≈ center

# The reconstruction returns one complex value per voxel, echo and coil. The dimensions get the
# names of the MRI axes; the echo dimension holds the echo times, the coil dimension the coil
# numbers as labels. `meta` is free: the package reads none of it, and the keys here are an example.

reco = zeros(ComplexF32, 64, 64, 8, 3, 4)
img = Tomogram(reco, g;
                dims=(read=GridAxis(1), phase=GridAxis(2), slice=GridAxis(3),
                      echo=NumericAxis([5.0, 10.0, 15.0]; unit="ms"), coil=CategoricalAxis(1:4)),
                meta=(quantity="MR signal", unit="a.u.", method="direct reconstruction"))
summary(img)

# A user of the image selects by name or by value. A selection keeps the positions of its voxels:
# slice 4 has its center 2.5 mm from the volume center, against the slice direction:

summary(selectvalue(img; echo=10.0, coil=2)), fov_center(geometry(img[slice=4])) ≈ center - 2.5 * dir_slice

# ## MPI: contrasts and a time series
#
# An MPI reconstruction is placed in the coordinates of its scanner. The package that reads the
# scanner data defines a space for it, a type of its own (see [Define a Space](@ref)):

struct MPIScanner <: AbstractSpace end

# 20 × 20 × 10 voxels over 40 × 40 × 20 mm, centered 5 mm from the center of the scanner along
# `+z`; two tracers and 50 frames, 21.5 ms apart. The grid dimensions sit between the contrast and
# the time dimension, in the order the reconstruction produces them:

matrix = (20, 20, 10)
voxel = (40.0, 40.0, 20.0) ./ matrix
g = GridGeometry(matrix; spacing=voxel, center=(0.0, 0.0, 5.0), space=MPIScanner())
c = rand(Float32, 2, 20, 20, 10, 50)
mpi = Tomogram(c, g;
                dims=(contrast=CategoricalAxis(["tracer A", "tracer B"]),
                      x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                      time=NumericAxis(0.0215 .* (0:49); unit="s")),
                meta=(quantity="concentration", unit="mmol/L"))
summary(mpi)

# The same functions apply as for the MRI image. [`Tomograms.griddims`](@ref) gives the array
# dimensions of the grid axes:

summary(selectvalue(mpi; contrast="tracer B", time=0.5)), Tomograms.griddims(mpi)

# ## Checklist
#
# * The origin is the center of the first voxel. Where the scanner reports the center of the field
#   of view, pass it as `center`.
# * Spacings are positive; a flipped axis is a direction column with the opposite sign.
# * The columns of the direction are orthonormal. Values read from files in `Float32` are
#   accepted.
# * A 2D slice in a 3D space has an origin of length 3 and a 3 × 2 direction.
# * The element type of the geometry is the floating-point type of spacing, voxel size, origin,
#   center and direction. Integers do not count. Without floating-point numbers it is `Float64`.
#   The keyword `eltype` sets it directly. `transform_geometry` keeps the type of the grid.
# * The space says which coordinate system the positions are in. Use [`LPS`](@ref) or
#   [`RAS`](@ref) for patient coordinates. For scanner coordinates, use a space defined by the
#   package that reads the scanner data. Where the metadata relates the scanner to the patient,
#   a method of [`transform_between`](@ref) makes that available.
# * Every dimension has a name; non-grid dimensions have coordinates with a unit
#   ([`NumericAxis`](@ref)) or labels ([`CategoricalAxis`](@ref)).
# * The data may be any array, also on a GPU: the image wraps it, and `parent(img)` returns it as
#   it is.
# * The metadata says what the values are and how they were computed.
