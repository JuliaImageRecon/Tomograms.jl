# # Measure a Tracer in Segmented Organs
#
# The anatomical image of the mouse shows its organs; the dynamic tracer image shows a tracer
# passing through them. The tracer image alone cannot tell which voxels belong to which organ. This
# tutorial segments the organs on the anatomical image, brings the segmentation into the tracer
# scanner and computes the mean concentration in every organ over time.
#
# See also [Overlay Images from Two Modalities](@ref) for the two images and the transform between
# them, [Segments and Layers](@ref) for how segmentations are stored, and [Produce a
# Segmentation](@ref) for other ways to create them.

using Tomograms, CairoMakie, ImageSegmentation
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "mouse.jl")) #hide
nothing #hide

# ## The images
#
# Both images are simulated (`docs/utils/mouse.jl`). The anatomical image lies in the patient space
# [`LPS`](@ref), the tracer image in the space of the tracer scanner, and `t` maps positions in the
# tracer scanner to LPS:

anat = mouse_anatomy()
tracer = mouse_tracer()
t = mouse_transform()
summary(anat), summary(tracer)

# ## Segmenting the organs
#
# Seeded region growing of ImageSegmentation.jl grows a region from every seed into the voxels of
# similar value. It works on the array, so the seeds are voxel indices; [`world_to_index`](@ref)
# finds the voxel at a position. The seeds at the organ centers get the labels 1 to 5. A seed in the
# rest of the body gets the label 6, a seed outside the body the label 7:

g = geometry(anat)
seed(p, label) = (CartesianIndex(Tuple(round.(Int, world_to_index(g, p)))), label)
centers = ("aorta" => (0.25, 4.0, 0.0), "kidney left" => (5.5, 4.0, 4.0), "kidney right" => (-5.5, 4.0, 6.0),
           "liver" => (-1.5, -3.0, 16.0), "bladder" => (0.0, -2.0, -22.0))
organ_seeds = [seed(p, k) for (k, (_, p)) in enumerate(centers)]
seeds = [organ_seeds; seed((8.0, -5.0, -5.0), 6); seed((-15.0, -11.0, -30.0), 7)]
regions = labels_map(seeded_region_growing(parent(anat), seeds))
nothing #hide

# The labels 1 to 5 are the organs. The body and the space around it are not segments, so their
# labels become 0. The labels on the anatomical grid, with names, make the segmentation:

labels = Tomogram(UInt8.(ifelse.(regions .> 5, 0, regions)), Tomograms.domain(anat))
seg = Segmentation(labels, [first(c) for c in centers])
segments(seg)

# The volume of an organ is its number of voxels times the volume of a voxel. The kidneys are
# ellipsoids of 4/3 π · 2.5 · 2.5 · 4.5 ≈ 118 mm³. The bladder is a ball of 4/3 π · 3.5³ ≈ 180 mm³:

volume(s, name) = count(parent(segment(s, name))) * prod(spacing(geometry(s)))
[name => volume(seg, name) for (name, _) in centers]

# Counting voxels gives 116 mm³ for each kidney and 172 mm³ for the bladder. The voxels only
# approximate the curved surfaces.

# A slice keeps the segments. The axial anatomical slice through the kidneys, with the outlines of
# the segments:

kz = round(Int, world_to_index(g, (0.0, 0.0, 4.0))[3])
colors = (:red, :deepskyblue, :limegreen, :magenta, :darkorange) #hide
fig = Figure(size=(440, 380)) #hide
ax = world_axis(fig, (1, 1); title="anatomy, z = 4 mm", limits=((-16, 16), (-12, 12))) #hide
world_image!(ax, anat[z=kz]; colorrange=(0, 1)) #hide
for ((name, _), color) in zip(centers, colors) #hide
  m = segment(seg[z=kz], name) #hide
  any(parent(m)) && mask_outline!(ax, m; color, linewidth=2) #hide
end #hide
save("segmentations_anatomy.png", fig) #hide
nothing #hide
# ![The axial anatomical slice through the kidneys with the outlines of the segmented organs](segmentations_anatomy.png)

# The gray scale shows the anatomy from 0 to 1. The outlines show the aorta (red), the left kidney
# at `+x` (blue) and the right kidney (green). The liver and the bladder do not reach this slice.
# The faint checkerboard is the weak pattern the simulation adds in place of noise.
#
# ## The segmentation in the tracer scanner
#
# The segmentation lies in LPS, the tracer image in the tracer scanner. [`resample`](@ref) brings
# the segmentation onto the tracer grid. For each tracer voxel it needs the matching position in the
# segmentation, so the transform goes from the tracer scanner to LPS. That is `t` itself, not its
# inverse. Every tracer voxel takes the label at its center, and the organs keep their names:

on_tracer = resample(seg, geometry(tracer), t)
summary(on_tracer)

# A tracer voxel of 2 mm holds 32 anatomical voxels of 0.5 × 0.5 × 1 mm. On the tracer grid the
# organs are coarser, and their volumes change:

[name => volume(on_tracer, name) for (name, _) in centers]

# The kidneys lose 4 mm³ each and the bladder gains 12 mm³. The thin aorta loses most, a sixth of
# its volume.

# ## Tracer in the organs over time
#
# The masks of the organs select voxels of every tracer frame, since they lie on the same grid. The
# mean concentration in an organ, frame by frame:

times = axis(tracer, :time)
mean_over(img, mask) = [sum(parent(img[time=k])[mask]) / count(mask) for k in 1:length(times)]
curves = [name => mean_over(tracer, parent(segment(on_tracer, name))) for (name, _) in centers]
[name => round(maximum(c); digits=3) for (name, c) in curves]

# In the simulation the concentration peaks at 1.0 in the aorta, 0.9 in the kidneys and 0.5 in the
# liver. In the bladder it rises toward 0.6. The means peak at 0.28, 0.43, 0.36 and 0.31. The tracer
# image is blurred, so a voxel at the edge of an organ holds only part of the organ's tracer, and
# the segments include these edge voxels. The aorta is 2.4 mm across, so most of its voxels are edge
# voxels. Resampling also plays a part: each tracer voxel takes the label at its center, even when
# most of the voxel lies outside the organ.
#
# The single voxel at the center of the left kidney in [Analyze a Dynamic Image](@ref) reaches 0.69;
# the mean over the whole kidney reaches 0.43.

f = 12 #hide
kzm = round(Int, world_to_index(geometry(tracer), inv(t)([5.5, 4.0, 4.0]))[3]) #hide
fig = Figure(size=(1050, 380)) #hide
ax = world_axis(fig, (1, 1); title="tracer, z = $(index_to_world(geometry(tracer), (1, 1, kzm))[3]) mm, t = $(times[f]) s", #hide
                limits=((-20, 20), (-16, 16))) #hide
world_image!(ax, tracer[z=kzm, time=f]; colormap=:inferno, colorrange=(0, 0.7)) #hide
for ((name, _), color) in zip(centers, colors) #hide
  m = segment(on_tracer[z=kzm], name) #hide
  any(parent(m)) && mask_edges!(ax, m; color, linewidth=2) #hide
end #hide
ax2 = Axis(fig[1, 2]; xlabel="time (s)", ylabel="mean concentration (a.u.)") #hide
for ((name, c), color) in zip(curves, colors) #hide
  lines!(ax2, collect(times), c; color, label=name, linestyle=name == "kidney right" ? :dash : :solid) #hide
end #hide
vlines!(ax2, [times[f]]; color=:gray50, linestyle=:dot) #hide
Legend(fig[1, 3], ax2) #hide
save("segmentations_curves.png", fig) #hide
nothing #hide
# ![A tracer frame with the outlines of the organs, and the mean concentration in every organ over time](segmentations_curves.png)

# Left: the tracer frame at 1.1 s in the slice through the left kidney, colors from 0 to 0.7. The
# outlines of the segments follow the 2 mm voxels of the tracer grid, in the colors of the curves.
# Right: the mean concentration per organ; the dotted line marks 1.1 s. Both kidneys have nearly the
# same curve, so the right kidney is dashed. At 1.1 s the aorta is nearly
# empty and the kidneys are at their maximum. The small bump of the bladder curve before 0.5 s and
# the slow tail of the aorta curve are tracer from neighboring organs that the blur spreads into
# these segments.
