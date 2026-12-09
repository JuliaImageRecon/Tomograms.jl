# The simulated mouse of the tutorials: an anatomical volume (as from CT or MRI) in the patient space
# LPS and a dynamic tracer image (as from SPECT, PET or MPI) in the coordinates of a tracer scanner,
# with the transform between both. Included invisibly by the tutorials. Lengths in millimeters;
# LPS: +x toward the left of the mouse, +y toward its back, +z toward its head.

using Tomograms, LinearAlgebra

struct TracerScanner <: AbstractSpace end

inside_ellipsoid(p, center, radii) = sum(abs2, (p .- center) ./ radii) <= 1

# the aorta: a tilted cylinder of radius 1.2 mm from the tail to the head
const AORTA_A = [3.0, 5.5, -26.0]
const AORTA_B = [-2.5, 2.5, 26.0]
function in_aorta(p)
  d = AORTA_B - AORTA_A
  s = clamp(dot(p - AORTA_A, d) / dot(d, d), 0, 1)
  sum(abs2, p - (AORTA_A + s * d)) <= 1.2^2
end

# the organs: name, a test for a position, value in the anatomical image
const ORGANS = (("aorta", in_aorta, 0.9),
                ("kidney left", p -> inside_ellipsoid(p, (5.5, 4.0, 4.0), (2.5, 2.5, 4.5)), 0.8),
                ("kidney right", p -> inside_ellipsoid(p, (-5.5, 4.0, 6.0), (2.5, 2.5, 4.5)), 0.8),
                ("liver", p -> inside_ellipsoid(p, (-1.5, -3.0, 16.0), (9.0, 4.5, 6.0)), 0.6),
                ("bladder", p -> inside_ellipsoid(p, (0.0, -2.0, -22.0), (3.5, 3.5, 3.5)), 1.0))
in_body(p) = inside_ellipsoid(p, (0.0, 0.0, 0.0), (12.0, 9.5, 30.0))
organ_at(p) = findfirst(o -> o[2](p), ORGANS)            # an index into ORGANS, or nothing

# anatomy: 64 x 48 x 64 voxels of 0.5 x 0.5 x 1 mm; the body 0.3, organs brighter, a weak periodic
# pattern (amplitude 0.03) in place of noise
function anatomy_value(p)
  in_body(p) || return 0.0
  k = organ_at(p)
  (k === nothing ? 0.3 : ORGANS[k][3]) + 0.03 * sin(5p[1] + 3p[2] + 2p[3])
end
function mouse_anatomy()
  g = GridGeometry((64, 48, 64); spacing=(0.5, 0.5, 1.0), center=(0.0, 0.0, 0.0), space=LPS())
  Tomogram([anatomy_value(index_to_world(g, Tuple(i))) for i in CartesianIndices(size(g))], g;
            axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
end

# the mouse in the tracer scanner: rotated by 10 degrees about z and shifted; the transform maps
# positions in the tracer scanner to positions in LPS
mouse_transform() = AffineTransform([cosd(10) -sind(10) 0; sind(10) cosd(10) 0; 0 0 1], [2.0, -1.5, 1.0];
                                    source=TracerScanner(), target=LPS())

# tracer: 20 x 16 x 34 voxels of 2 mm and 40 frames, 0.1 s apart. The tracer passes the aorta
# first, then the liver and the kidneys, and collects in the bladder.
uptake(time, t0, a, tau) = time > t0 ? a * (time - t0) / tau * exp(1 - (time - t0) / tau) : 0.0
# the concentration in an organ over time
function curve(name, time)
  name == "aorta" ? uptake(time, 0.1, 1.0, 0.15) :
  name == "liver" ? uptake(time, 0.2, 0.5, 0.6) :
  name == "bladder" ? (time > 1.2 ? 0.6 * (1 - exp(-(time - 1.2) / 1.0)) : 0.0) :
  uptake(time, 0.5, 0.9, 0.6)                              # kidneys
end
# Separable Gaussian blur of a 3D array with standard deviation `sigma` in voxels (zero outside).
function blur(A, sigma)
  r = ceil(Int, 3sigma)
  w = exp.(-(-r:r) .^ 2 ./ (2sigma^2))
  w ./= sum(w)
  for d in 1:3
    B = zero(A)
    for I in CartesianIndices(A), (j, o) in enumerate(-r:r)
      J = I + CartesianIndex(ntuple(e -> e == d ? o : 0, 3))
      checkbounds(Bool, A, J) && (B[I] += w[j] * A[J])
    end
    A = B
  end
  A
end

# The share of every organ in every tracer voxel, as the tracer scanner sees it: the organs on a grid
# of 0.5 mm, blurred with a Gaussian of 1.2 mm standard deviation (the resolution of the scanner),
# averaged over each voxel of 2 mm.
function organ_maps(g)
  fine = GridGeometry(4 .* size(g); spacing=(0.5, 0.5, 0.5), center=Tuple(fov_center(g)), space=space(g))
  t = mouse_transform()
  labels = [something(organ_at(t(index_to_world(fine, Tuple(i)))), 0) for i in CartesianIndices(size(fine))]
  map(1:length(ORGANS)) do k
    b = blur(Float64.(labels .== k), 1.2 / 0.5)
    [sum(b[4i-3:4i, 4j-3:4j, 4l-3:4l]) / 64 for i in 1:size(g, 1), j in 1:size(g, 2), l in 1:size(g, 3)]
  end
end

function mouse_tracer()
  g = GridGeometry((20, 16, 34); spacing=(2.0, 2.0, 2.0), center=(0.0, 0.0, 0.0), space=TracerScanner())
  times = NumericAxis(0.1 .* (0:39); unit="s")
  maps = organ_maps(g)
  data = zeros(size(g)..., length(times))
  for (n, time) in enumerate(times), k in eachindex(ORGANS)
    data[:, :, :, n] .+= curve(ORGANS[k][1], time) .* maps[k]
  end
  Tomogram(data, g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=times),
            meta=(quantity="tracer concentration", unit="a.u."))
end
