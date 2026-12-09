# # Explore a Tomographic Image
#
# The tutorials follow one simulated mouse, imaged twice: an anatomical image, as from CT or MRI,
# and a tracer image, as from SPECT, PET or MPI. This tutorial explores the anatomical image, which
# shows the body, the aorta, the kidneys, the liver and the bladder. It finds voxels by position,
# draws slices in millimeters, measures the bladder and follows the tilted aorta. [Domains, Grids and
# Spaces](@ref) explains the conventions.

using Tomograms, CairoMakie, LinearAlgebra
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "mouse.jl")) #hide
nothing #hide

# ## The image
#
# The image is simulated. Two files of these docs are included at the top of every tutorial:
# `docs/utils/mouse.jl` simulates the mouse, and `docs/utils/figures.jl` holds small plotting
# helpers that draw every pixel at its position in millimeters. `mouse_anatomy()` evaluates the
# anatomy of the mouse at every voxel center. A weak periodic pattern stands in for noise.
#
# The image has 64 × 48 × 64 voxels of 0.5 × 0.5 × 1 mm. It lies in the patient space [`LPS`](@ref):
# `+x` points to the left of the mouse, `+y` to its back, `+z` to its head. Its array dimensions are
# named `x`, `y` and `z`:

anat = mouse_anatomy()
summary(anat)

#-

g = geometry(anat)

# The origin is the center of the first voxel, the spacing the distance between voxel centers. The
# volume extends over [`fov`](@ref) millimeters along each index axis, around its center:

fov(g), fov_center(g)

# ## Slices in millimeters
#
# Selecting one index gives a 2D image that keeps its place in the volume. [`world_to_index`](@ref)
# finds the index of a position, and rounding gives the nearest slice. The axial slice passes
# through the kidneys near `z = 4` mm. The coronal slice passes near `y = 3.5` mm, the sagittal
# slice near `x = 0`:

kz = round(Int, world_to_index(g, (0.0, 0.0, 4.0))[3])
ky = round(Int, world_to_index(g, (0.0, 3.5, 0.0))[2])
kx = round(Int, world_to_index(g, (0.0, 0.0, 0.0))[1])
axial, coronal, sagittal = anat[z=kz], anat[y=ky], anat[x=kx]
index_to_world(geometry(axial), (1, 1))

# The first pixel of the axial slice lies at `z = 3.5` mm, the height of the slice in the volume.
#
# The figure draws the three slices in the coordinates of the space, so the voxels of 1 mm along `z`
# appear as long as they are. The gray scale runs from 0 to 1. In the axial slice the left kidney
# lies at `+x`, on the right of the figure. The aorta lies between the kidneys. The coronal and the
# sagittal slice show the aorta only in part, because it runs at a tilt. The sagittal slice also
# shows the liver toward the head and the bladder toward the tail:

fig = Figure(size=(1050, 420)) #hide
for (j, (title, s, coords, xl, yl, lim)) in enumerate(((("axial, z = $(index_to_world(g, (1, 1, kz))[3]) mm"), axial, (1, 2), "x (mm)", "y (mm)", ((-16, 16), (-12, 12))), #hide
    ("coronal, y = $(index_to_world(g, (1, ky, 1))[2]) mm", coronal, (1, 3), "x (mm)", "z (mm)", ((-16, 16), (-32, 32))), #hide
    ("sagittal, x = $(index_to_world(g, (kx, 1, 1))[1]) mm", sagittal, (2, 3), "y (mm)", "z (mm)", ((-12, 12), (-32, 32))))) #hide
  ax = world_axis(fig, (1, j); title, xlabel=xl, ylabel=yl, limits=lim) #hide
  j == 3 && (ax.xticks = -12:6:12) #hide
  world_image!(ax, s; coords, colorrange=(0, 1)) #hide
end #hide
save("explore_slices.png", fig) #hide
nothing #hide
# ![Axial, coronal and sagittal slices of the mouse, in millimeters](explore_slices.png)

# ## Positions and voxels
#
# [`index_to_world`](@ref) gives the position of a voxel, [`world_to_index`](@ref) the fractional
# index of a position. The left kidney is centered at `(5.5, 4.0, 4.0)` mm:

i = world_to_index(g, (5.5, 4.0, 4.0))

# The position lies halfway between voxel centers along all three axes. `round` picks one of the
# eight neighboring voxels. Its value is about 0.8, the value of the kidney:

anat[round.(Int, i)...]

# A position outside the voxels of the image is not in the grid:

(5.5, 4.0, 4.0) in g, (5.5, 4.0, 40.0) in g

# ## Measuring in millimeters
#
# The simulated bladder is a ball of radius 3.5 mm, centered at `(0, -2, -22)` mm. It is the
# brightest organ, with values around 1.0. Its voxels give its center and its volume: their number
# times the volume of one voxel, which takes the 1 mm along `z` into account:

bladder = findall(>(0.95), parent(anat))
positions = [index_to_world(g, Tuple(c)) for c in bladder]
center = sum(positions) / length(positions)
volume = length(bladder) * prod(spacing(g))
center, volume, 4 / 3 * pi * 3.5^3

# The center is exactly that of the ball. The volume, 172 mm³, is 4 % below that of the ball, since
# the voxels only approximate its round surface.
#
# ## Along the aorta
#
# The aorta of the simulated mouse is a tube of 1.2 mm radius. It runs at a tilt from the tail to
# the head:

tail, head = [3.0, 5.5, -26.0], [-2.5, 2.5, 26.0]

# So none of the slices above shows it whole. A grid whose first index axis runs along the aorta
# follows it exactly. Its direction matrix `D` holds three columns:
#
# * `u`, along the aorta;
# * `v`, perpendicular to `u` and to the `z` axis; here it points mostly toward the belly (`-y`);
# * `w = u × v`.
#
# The grid has 120 × 40 × 1 voxels of 0.5 mm and is centered on the middle of the aorta:

u = normalize(head - tail)
v = normalize([-u[2], u[1], 0.0])
D = hcat(u, v, cross(u, v))
middle = (tail + head) / 2
plane = GridGeometry((120, 40, 1); spacing=(0.5, 0.5, 0.5), center=Tuple(middle), direction=D, space=LPS())
reformat = resample(anat, plane);

# A profile along the aorta uses the same directions, with a grid of 120 × 1 × 1 voxels:

line = GridGeometry((120, 1, 1); spacing=(0.5, 0.5, 0.5), center=Tuple(middle), direction=D, space=LPS())
profile = parent(resample(anat, line))[:, 1, 1];

#-

fig = Figure(size=(1000, 360)) #hide
ax = Axis(fig[1, 1]; aspect=DataAspect(), title="plane along the aorta", xlabel="along the aorta (mm)", #hide
          ylabel="across (mm)") #hide
heatmap!(ax, 0.5 .* ((1:120) .- 60.5), 0.5 .* ((1:40) .- 20.5), parent(reformat)[:, :, 1]; colormap=:grays, #hide
         colorrange=(0, 1)) #hide
ax = Axis(fig[1, 2]; title="profile along the aorta", xlabel="along the aorta (mm)", ylabel="value") #hide
lines!(ax, 0.5 .* ((1:120) .- 60.5), profile) #hide
save("explore_aorta.png", fig) #hide
nothing #hide
# ![The plane along the aorta and a profile along its axis](explore_aorta.png)

# The plane uses the gray scale from 0 to 1. It shows the aorta whole, about 52 mm long, from the
# tail (left) to the head (right). The profile follows the value of the aorta, about 0.9, with the
# weak pattern of the simulation on it. Beyond both ends it falls to the body and then to 0.
# `resample` interpolates linearly by default ([`LinearResampler`](@ref)), from voxels of 0.5 × 0.5
# × 1 mm.
