# # Analyze a Dynamic Image
#
# The tracer image of the mouse is a time series: 40 frames, images 0.1 s apart, while a tracer
# passes through the aorta, the liver and the kidneys and collects in the bladder. This tutorial
# shows the frames and selects them by time. It then reduces the series over time and follows the
# tracer at the centers of the organs. [Overlay Images from Two Modalities](@ref) introduces the
# tracer image; [Measure a Tracer in Segmented Organs](@ref) measures it in whole organs.

using Tomograms, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "mouse.jl")) #hide
nothing #hide

# ## The time series
#
# The image is simulated (`docs/utils/mouse.jl`): 20 × 16 × 34 voxels of 2 mm in the coordinates of
# the tracer scanner, and a time dimension. The simulation blurs the organs with a Gaussian of 1.2
# mm standard deviation (a full width at half maximum of 2.8 mm), like the limited resolution of a
# tracer scanner. The concentration is in arbitrary units (a.u.).
#
# The time dimension is a [`NumericAxis`](@ref): the time of every frame, with its unit. The
# metadata says what the values are:

tracer = mouse_tracer()
summary(tracer)

#-

times = axis(tracer, :time)
first(times), last(times), Tomograms.unit(times), meta(tracer)

# `dims` and `unit` are public but not exported, so they are called with the module name.
#
# ## Frames over time
#
# A 3D frame is hard to show at once. Its maximum along `y`, the maximum intensity projection, shows
# every organ in one 2D image, a view from the front of the mouse. `maximum` with `dims` gives an
# image. The reduced axis keeps one voxel, which sits at the center of the grid and is as large as
# the whole grid. `dropdims` removes the axis:

mip = dropdims(maximum(tracer; dims=2); dims=2)
summary(mip)

# The projection keeps the time dimension, so it is a series of 2D images. The animation shows the
# frames in turn, in the coordinates of the tracer scanner. The colors show the concentration from 0
# to 0.7:

k = Observable(1) #hide
fig = Figure(size=(380, 500)) #hide
lim = ((-20, 20), (-34, 34)) #hide
ax = world_axis(fig, (1, 1); title=lift(k -> "t = $(round(times[k]; digits=1)) s", k), limits=lim, ylabel="z (mm)") #hide
xs, zs = axiscoords(geometry(tracer), 1), axiscoords(geometry(tracer), 3) #hide
heatmap!(ax, xs, zs, lift(k -> parent(mip)[:, :, k], k); colormap=:inferno, colorrange=(0, 0.7)) #hide
record(fig, "dynamic_frames.gif", 1:40; framerate=8) do i #hide
  k[] = i #hide
end #hide
nothing #hide
# ![The maximum intensity projection of every frame over time](dynamic_frames.gif)

# The tracer appears in the aorta first, then in the liver and the kidneys, and collects in the
# bladder at the bottom.
#
# ## Selecting frames
#
# [`selectvalue`](@ref) picks the frame nearest to a time. Integers are indices: `tracer[:, :, :,
# 12]` and `tracer[time=12]` both give frame 12. Each result is a 3D image on the same grid. Frame
# 12 is at 1.1 s:

early = selectvalue(tracer; time=0.3)
late = tracer[time=12]
times[12], geometry(late) === geometry(tracer)

# ## Reductions over time
#
# Reductions over the time dimension keep the grid. The maximum over time shows every voxel the
# tracer reached. The time dimension keeps size 1, as the plain index range `Base.OneTo(1)` without
# times, because the result belongs to no single time:

peak = maximum(tracer; dims=4)
summary(peak), axis(peak, :time)

#-

fig = Figure(size=(1050, 500)) #hide
for (j, (title, img, range)) in enumerate((("t = 0.3 s", dropdims(maximum(early; dims=2); dims=2), (0, 0.7)), #hide
                                           ("t = 1.1 s", dropdims(maximum(late; dims=2); dims=2), (0, 0.7)), #hide
                                           ("maximum over time", dropdims(maximum(peak; dims=(2, 4)); dims=(2, 4)), (0, 0.7)))) #hide
  axj = world_axis(fig, (1, j); title, limits=lim, ylabel=j == 1 ? "z (mm)" : "") #hide
  heatmap!(axj, xs, zs, parent(img); colormap=:inferno, colorrange=range) #hide
end #hide
save("dynamic_reductions.png", fig) #hide
nothing #hide
# ![Projections of the frames at 0.3 s and 1.1 s and of the maximum over time](dynamic_reductions.png)

# The figure shows maximum intensity projections along `y`, colors from 0 to 0.7. At 0.3 s the
# tracer fills the aorta and reaches the liver. At 1.1 s it is in the kidneys and the liver, and the
# aorta is nearly empty. The maximum over time shows all organs it passed.
#
# ## The tracer at chosen positions
#
# The curve of a voxel over time follows the tracer at one place. The places are the centers of the
# organs in the simulation, given in [`LPS`](@ref), the patient space of the anatomical image. The
# transform `t` maps the tracer scanner to LPS, so its inverse maps LPS positions into the tracer
# scanner. [`world_to_index`](@ref) then gives the voxel:

t = mouse_transform()
places = ("aorta" => [0.25, 4.0, 0.0], "liver" => [-1.5, -3.0, 16.0], "kidney left" => [5.5, 4.0, 4.0],
          "bladder" => [0.0, -2.0, -22.0])
voxel(p) = round.(Int, world_to_index(geometry(tracer), inv(t)(p)))
curves = [name => parent(tracer)[voxel(p)..., :] for (name, p) in places]
[name => (time=times[argmax(c)], value=round(maximum(c); digits=2)) for (name, c) in curves]

# The maxima come in order: the aorta at 0.3 s, the liver at 0.8 s, the left kidney at 1.1 s. The
# bladder still rises at the last frame. The aorta voxel reaches much less than the simulated
# concentration of 1.0: the blur spreads the tracer of the thin vessel over its neighbors. The
# curves are plotted against the times of the frames:

fig = Figure(size=(680, 360)) #hide
ax = Axis(fig[1, 1]; xlabel="time (s)", ylabel="concentration (a.u.)") #hide
for ((name, c), color) in zip(curves, (:red, :magenta, :deepskyblue, :darkorange)) #hide
  lines!(ax, collect(times), c; color, label=name) #hide
end #hide
Legend(fig[1, 2], ax) #hide
save("dynamic_curves.png", fig) #hide
nothing #hide
# ![The concentration at four positions over time](dynamic_curves.png)
