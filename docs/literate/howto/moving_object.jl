# # Place the Frames of a Moving Object
#
# Some scanners image only a slab of an object at a time, a few voxels thick. Moving the object
# through the scanner then gives frames that show different slices of the object. This guide
# resamples each frame to its position in the object and averages the frames into one volume.
# [Domains, Grids and Spaces](@ref) explains spaces and transforms.

using Tomograms, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "mouse.jl")) #hide
nothing #hide

# ## The frames lie on one grid in the scanner
#
# The scanner sees the same slab in every frame, so all frames share one grid in the space of the
# scanner. It has 64 × 48 × 3 voxels of 0.5 × 0.5 × 1 mm, centered in the scanner. The scanner gets
# its own space, `SlabScanner`:

struct SlabScanner <: AbstractSpace end
slab = GridGeometry((64, 48, 3); spacing=(0.5, 0.5, 1.0), center=(0, 0, 0), space=SlabScanner())
fov(slab)

# The bed moves the simulated mouse of the tutorials through the slab, 3 mm per frame along `z`, in
# 20 frames 0.25 s apart. The axes of the scanner are parallel to those of the mouse. In frame `k`,
# the point at `(x, y, z)` in the scanner is the point at `(x, y, z + z_k)` in the mouse, so `z_k`
# is where the center of the slab lies along the mouse, from -28.5 mm (tail) to 28.5 mm (head).
# These are 20 transforms from the scanner into the patient space [`LPS`](@ref) of the mouse, one
# per frame, as a [`TransformSeries`](@ref) along the time dimension:

z = -28.5 .+ 3.0 .* (0:19)
move = TransformSeries([AffineTransform([1 0 0; 0 1 0; 0 0 1], [0.0, 0.0, zk]; source=SlabScanner(), target=LPS())
                        for zk in z]; dim=:time)
length(move), source(move), target(move)

# Here the frames are simulated: each voxel of frame `k` takes the anatomy of the mouse at its
# position, mapped by the `k`-th transform. A scanner would deliver this 4D image:

frames = [anatomy_value(move[k](index_to_world(slab, (i, j, l)))) for i in 1:64, j in 1:48, l in 1:3, k in 1:20]
img = Tomogram(frames, slab;
                axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=NumericAxis(0.25 .* (0:19); unit="s")))
summary(img)

# In the scanner, the frames show different slices of the mouse at the same place. The figure shows
# the middle slice of the slab in four frames, gray scale from 0 to 1. Each title gives `z_k`, where
# the slab lies along the mouse in that frame:

fig = Figure(size=(1200, 320)) #hide
for (j, k) in enumerate((4, 9, 12, 17)) #hide
  axj = world_axis(fig, (1, j); title="frame $k, slab at z = $(z[k] + 0.0) mm", limits=((-16, 16), (-12, 12)), #hide
                   ylabel=j == 1 ? "y (mm)" : "") #hide
  world_image!(axj, img[z=2, time=k]; colorrange=(0, 1)) #hide
end #hide
save("moving_frames.png", fig) #hide
nothing #hide
# ![The middle slice of the slab in four frames](moving_frames.png)

# ## Each frame at its place in the mouse
#
# For every voxel of the output grid, [`resample`](@ref) looks up where that voxel lies in the
# frame. So it needs transforms from the space of the output grid (LPS) to the space of the image
# (the scanner): the inverses of `move`, `inv(move)`. With a series, every frame is resampled with
# its own transform. The output grid covers the whole mouse:

body = GridGeometry((64, 48, 64); spacing=(0.5, 0.5, 1.0), center=(0, 0, 0), space=LPS())
placed = resample(img, body, inv(move); fillvalue=NaN)
summary(placed)

# Every frame of `placed` covers only its slab of the mouse; all other voxels hold the `fillvalue`,
# `NaN`. The first and last covered slice of the body grid in each frame:

covered = .!isnan.(parent(placed))
slices(k) = extrema(findall(vec(any(covered[:, :, :, k]; dims=(1, 2)))))
[slices(k) for k in 1:20]

# Each frame covers 3 slices, and frame `k + 1` starts where frame `k` ends: the slab is 3 mm thick
# and the bed moves 3 mm per frame.
#
# ## One volume from all frames
#
# The volume is the mean over the frames that cover a voxel. Here each covered voxel lies in exactly
# one frame; the mean matters when slabs overlap (see Limits). A voxel that no frame covers stays
# `NaN`; here these are the two slices at each end of the body grid, beyond the first and last slab:

values = ifelse.(covered, parent(placed), 0.0)
counts = dropdims(sum(covered; dims=4); dims=4)
volume = Tomogram(dropdims(sum(values; dims=4); dims=4) ./ ifelse.(counts .> 0, counts, NaN), body;
                   axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
count(isnan, parent(volume)) ÷ (64 * 48)

# The largest difference between the assembled volume and the anatomy, evaluated directly on the
# same grid, over all covered voxels:

anat = mouse_anatomy()
inside = .!isnan.(parent(volume))
maximum(abs, parent(volume)[inside] .- parent(anat)[inside])

# The slab voxels lie on voxel centers of the body grid, so the assembled volume equals the anatomy
# wherever a frame covers it. The figure shows both in the coronal slice through the kidneys, the
# plane of constant `y` at y = 4 mm, gray scale from 0 to 1. The slices that no frame covers are
# white:

fig = Figure(size=(620, 520)) #hide
ky = round(Int, world_to_index(body, (0.0, 4.0, 0.0))[2]) #hide
for (j, (title, im)) in enumerate((("assembled from 20 frames", volume[y=ky]), ("anatomy", anat[y=ky]))) #hide
  axj = world_axis(fig, (1, j); title, xlabel="x (mm)", ylabel=j == 1 ? "z (mm)" : "", limits=((-16, 16), (-32, 32))) #hide
  world_image!(axj, im; coords=(1, 3), colorrange=(0, 1)) #hide
end #hide
save("moving_volume.png", fig) #hide
nothing #hide
# ![The volume assembled from the frames, and the anatomy](moving_volume.png)

# ## Limits
#
# * The bed position of every frame must be known. It comes from the scanner or from a registration;
#   the package that reads the data builds the series.
# * If the bed moves farther than the slab thickness per frame, the slices between the slabs stay
#   `NaN`. If it moves less, the slabs overlap and the mean averages them.
# * Here the slab voxels fall on voxel centers of the body grid. Otherwise `resample` interpolates
#   between the voxels of the slab, and it reads only up to half a spacing beyond the outermost slab
#   voxel centers, so the edges of a slab decide which body slices a frame covers.
