# # Overlay Images from Two Modalities
#
# The anatomical image of the mouse shows its organs; the tracer image shows where a tracer is. Each
# scanner reconstructs in its own coordinates, so the same coordinates in both images are different
# places in the mouse. The grids also differ: voxels of 0.5 × 0.5 × 1 mm against voxels of 2 mm.
# This tutorial gives each image its space, relates the spaces by a transform and resamples the
# tracer image onto the anatomical grid. [Explore a Tomographic Image](@ref) introduces the
# anatomical image. [Domains, Grids and Spaces](@ref) explains spaces and transforms, and [Define
# a Space](@ref) how packages define them.

using Tomograms, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "mouse.jl")) #hide
nothing #hide

# ## Two spaces
#
# The anatomical image lies in the patient space [`LPS`](@ref). The tracer scanner gets a space of
# its own. A space is a type: images and transforms carry it, and functions check it. A package that
# reads the tracer data defines it. Here the simulation in `docs/utils/mouse.jl` defines it as:
#
# ```julia
# struct TracerScanner <: AbstractSpace end
# ```
#
# In the tracer scanner the mouse lies rotated by 10 degrees about `z` and shifted by `(2, -1.5, 1)`
# mm. A registration finds this relation. Here it is given as the transform `t`, which maps a
# position in the tracer scanner to the same place in LPS:

t = mouse_transform()
source(t), target(t)

# ## The images
#
# The anatomical image has voxels of 0.5 × 0.5 × 1 mm in LPS. The tracer image has voxels of 2 mm in
# the tracer scanner and 40 frames, images 0.1 s apart. The frame at 1.1 s shows the tracer in the
# kidneys and the liver. The simulation blurs the organs with a Gaussian of 1.2 mm standard
# deviation, like the limited resolution of a tracer scanner, so they have soft edges:

anat = mouse_anatomy()
tracer = mouse_tracer()
frame = selectvalue(tracer; time=1.1)
summary(anat), summary(frame)

# The figure shows each image in its own coordinates. The anatomical slice lies near `z = 4` mm in
# LPS. The tracer slice is the one nearest to the same place, `z = 3` mm in the tracer scanner,
# which is `z = 4` mm in LPS. The gray scale shows the anatomy from 0 to 1, the colors the tracer
# from 0 to 0.7. Both images show two kidneys, but rotated and shifted against each other:

g = geometry(anat)
kz = round(Int, world_to_index(g, (0.0, 0.0, 4.0))[3])
kt = round(Int, world_to_index(geometry(frame), inv(t)([0.0, 0.0, 4.0]))[3])
fig = Figure(size=(820, 380)) #hide
lim = ((-20, 20), (-16, 16)) #hide
ax = world_axis(fig, (1, 1); title="anatomy, z = $(index_to_world(g, (1, 1, kz))[3]) mm in LPS", limits=lim) #hide
world_image!(ax, anat[z=kz]; colorrange=(0, 1)) #hide
ax = world_axis(fig, (1, 2); title="tracer, z = $(index_to_world(geometry(frame), (1, 1, kt))[3]) mm in the tracer scanner", limits=lim) #hide
world_image!(ax, frame[z=kt]; colormap=:inferno, colorrange=(0, 0.7)) #hide
save("overlay_images.png", fig) #hide
nothing #hide
# ![The anatomical and the tracer image, each in its own coordinates](overlay_images.png)

# ## Reading the tracer coordinates as LPS
#
# Overlaying the images by their coordinates alone puts the tracer in the wrong places. The tracer
# grid with its space set to LPS shows this:

gt = geometry(frame)
naive = Tomogram(parent(frame), GridGeometry(size(gt); spacing=Tuple(spacing(gt)), center=Tuple(fov_center(gt)),
                                                space=LPS());
                  axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
nothing #hide

# ## Resampling through the transform
#
# Without a transform, [`resample`](@ref) refuses, because the two grids are in different spaces:

try #hide
resample(frame, g)
catch e #hide
  print(sprint(showerror, e)) #hide
end #hide

# `resample` computes every voxel of the output grid from the input image at the same place. So it
# needs the transform from the space of the output grid (LPS) to the space of the image (the tracer
# scanner): the inverse of `t`. The result lies in LPS, on the anatomical grid:

overlay = resample(frame, g, inv(t))
space(overlay), isapprox(geometry(overlay), g)

# The figure shows the tracer over the anatomical slice through the kidneys. The colors show the
# tracer from 0.05 to 0.7; values below 0.05 are not drawn, and the colors are partly transparent,
# so the anatomy shows through. Left: the tracer coordinates read as LPS, shifted and rotated
# against the anatomy. Right: the tracer image resampled through the transform:

kn = round(Int, world_to_index(geometry(naive), (0.0, 0.0, 4.0))[3])
fig = Figure(size=(820, 380)) #hide
lim = ((-16, 16), (-12, 12)) #hide
ax = world_axis(fig, (1, 1); title="tracer coordinates read as LPS", limits=lim) #hide
world_image!(ax, anat[z=kz]; colorrange=(0, 1)) #hide
world_image!(ax, naive[z=kn]; colormap=(:inferno, 0.7), colorrange=(0.05, 0.7), lowclip=:transparent) #hide
ax = world_axis(fig, (1, 2); title="tracer resampled through the transform", limits=lim) #hide
world_image!(ax, anat[z=kz]; colorrange=(0, 1)) #hide
world_image!(ax, overlay[z=kz]; colormap=(:inferno, 0.7), colorrange=(0.05, 0.7), lowclip=:transparent) #hide
save("overlay_result.png", fig) #hide
nothing #hide
# ![The tracer image overlaid on the anatomy by its coordinates, and resampled through the transform](overlay_result.png)

# The resampled tracer lies on the kidneys. It reaches about 2 mm beyond them, because the tracer
# image is blurred and has voxels of 2 mm. Resampling moves the values to the right place; it adds
# no detail finer than the tracer voxels.
