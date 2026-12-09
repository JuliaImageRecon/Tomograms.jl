# # Simulate Data Without the Inverse Crime
#
# A simulation study reconstructs an image from simulated data and compares it with the truth. If
# the data is simulated with the same discretized model that the reconstruction inverts, the model
# error of measured data is missing, and the reconstruction looks better than it would on measured
# data. This is called the inverse crime. This guide simulates the data on a finer grid than the
# reconstruction grid. It compares the reconstruction with the truth averaged over each
# reconstruction pixel. [Domains, Grids and Spaces](@ref) explains the grids.

using Tomograms, ImagePhantoms, LinearAlgebra, CairoMakie
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## The truth and the grids
#
# The truth is analytic: the Shepp–Logan phantom of ImagePhantoms.jl, scaled to a field of view of
# 60 mm, so the head is 41 × 55 mm. Analytic objects can be evaluated on any grid. Two grids cover
# the same field of view of 64 mm, centered at the same point. The reconstruction grid has pixels of
# 2 mm. The simulation grid has pixels of 0.5 mm, 4 × 4 per reconstruction pixel.

objects = shepp_logan(SheppLoganToft(); fovs=(60, 60))
reco = GridGeometry((32, 32); spacing=(2.0, 2.0), center=(0, 0))
fine = GridGeometry((128, 128); spacing=(0.5, 0.5), center=(0, 0))
fov(reco) == fov(fine)

# ## A forward model
#
# The forward model is a blur, not a CT projection; any linear model shows the effect. Each of
# 40 × 40 detector positions measures the image through a Gaussian with a standard deviation of
# 2 mm. The weight of a pixel depends only on its distance to the detector position in millimeters,
# times the pixel area. So the same function builds the model for any grid; [`index_to_world`](@ref)
# gives the pixel positions.

detector = GridGeometry((40, 40); spacing=(1.5, 1.5), center=(0, 0))
psf(r) = exp(-sum(abs2, r) / (2 * 2.0^2)) / (2pi * 2.0^2)
system_matrix(g) = [psf(index_to_world(detector, Tuple(d)) - index_to_world(g, Tuple(v))) * prod(spacing(g))
                    for d in vec(CartesianIndices(size(detector))), v in vec(CartesianIndices(size(g)))]
simulate(img) = system_matrix(geometry(img)) * vec(parent(img))
nothing #hide

# The reconstruction minimizes ``\|A x - y\|^2 + \mu \|x\|^2`` on the reconstruction grid (Tikhonov
# regularization). Its solution is ``x = (A^T A + \mu I)^{-1} A^T y``. A larger ``\mu`` gives a
# smoother image that fits the data less closely. The code sets ``\mu`` to `lambda` times the mean of
# the diagonal of ``A^T A``, so that `lambda` does not depend on the scale of `A`:

A = system_matrix(reco)
function reconstruct(y, lambda)
  AtA = A' * A
  Tomogram(reshape((AtA + lambda * tr(AtA) / size(A, 2) * I) \ (A' * y), size(reco)), reco)
end
nothing #hide

# ## The truth on the reconstruction grid
#
# A reconstruction on the grid `reco` is compared with the truth on that grid. The model weights each
# pixel by its area, so a pixel value stands for the mean over the pixel. The truth is therefore the
# mean of the phantom over each pixel. `phantom` with `oversample` computes it, from 8 × 8 points
# spread over each pixel:

truth = phantom(reco, objects; oversample=8)
summary(truth)

# ## With and without the crime
#
# With the crime, the data comes from the same model on the reconstruction grid. Without it, the data
# comes from the phantom on the fine grid, averaged over 2 × 2 points per pixel, with the model on
# that grid. Neither run adds noise, so the two differ only in the discretization:

y_crime = A * vec(parent(truth))
y_fine = simulate(phantom(fine, objects; oversample=2))
rmse(a, b) = sqrt(sum(abs2, parent(a) .- parent(b)) / length(a))
lambdas = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
errors_crime = [rmse(reconstruct(y_crime, l), truth) for l in lambdas]
errors_fine = [rmse(reconstruct(y_fine, l), truth) for l in lambdas]
[lambdas errors_crime errors_fine]

# On this example, the error with the crime falls from 0.040 at `lambda = 1e-2` to 0.0012 at `1e-7`.
# Without the crime it stays between 0.039 and 0.043, and is smallest at `1e-3` among the values
# tried. The crime suggests a much smaller error, and a much smaller `lambda`, than the fine data
# supports.

fig = Figure(size=(1100, 360)) #hide
lim = ((-32, 32), (-32, 32)) #hide
for (j, (title, img)) in enumerate((("truth, averaged over the pixels", truth), #hide
                                    ("with the crime, lambda = 1e-6", reconstruct(y_crime, 1e-6)), #hide
                                    ("without it, lambda = 1e-6", reconstruct(y_fine, 1e-6)))) #hide
  axj = world_axis(fig, (1, j); title, limits=lim, ylabel=j == 1 ? "y (mm)" : "") #hide
  world_image!(axj, img; colorrange=(0, 1)) #hide
end #hide
axe = Axis(fig[1, 4]; xscale=log10, yscale=log10, xlabel="lambda", ylabel="error (RMSE)") #hide
lines!(axe, lambdas, errors_crime; label="with the crime") #hide
lines!(axe, lambdas, errors_fine; label="without it") #hide
axislegend(axe; position=:rb) #hide
save("inverse_crime.png", fig) #hide
nothing #hide
# ![The truth, reconstructions with and without the inverse crime, and their errors over lambda](inverse_crime.png)

# The images use a gray scale from 0 to 1. With the crime, the reconstruction at `lambda = 1e-6`
# matches the truth. Without it, the same weight amplifies the mismatch between the fine data and the
# coarse model into ripples. The right panel shows the root-mean-square difference of both
# reconstructions to the averaged truth, on log–log axes.
#
# ## Checklist
#
# * Simulate the data on a grid finer than the reconstruction grid, or from analytic objects. The
#   grids may also differ in position or orientation; [`resample`](@ref) and transforms connect them.
# * Compare the reconstruction with the truth averaged over its pixels, here
#   `phantom(reco, objects; oversample)`. If a model takes the image at the pixel centers, compare
#   with the phantom at the pixel centers instead.
# * Add noise to the simulated data. This example leaves it out, so that only the discretization
#   differs.
#
# ## Limits
#
# The example is 2D, free of noise, and its fine grid is aligned with the reconstruction grid. Its
# forward model is a blur that stands in for the model of a scanner.
