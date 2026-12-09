# Array operations of Base on images. Operations that keep every value at a known position give an
# image; the others give the plain array they give for `parent(img)`, or throw where they would
# reorder the data of an image in place.

# Reductions over dimensions (sum, maximum, extrema, ...): a reduced non-grid dimension keeps size 1
# with the plain index 1:1, a reduced grid dimension becomes one voxel at the center of the grid,
# with spacing and voxel size the extent of the grid along that axis (a projection).
function Base.mapreduce(f, op, img::AbstractTomogram; dims=:, kw...)
  r = mapreduce(f, op, parent(img); dims, kw...)
  dims isa Colon && return r
  ds = dims isa Integer ? (Int(dims),) : Tuple(Int.(dims))
  Tomogram(r, reduce_domain(domain(img), ds), meta(img))
end

# the grid with one voxel along the index axes `proj`, centered where the grid is centered
function project(g::GridGeometry{N}, proj::NTuple{N,Bool}) where {N}
  s, v, n = spacing(g), voxelsize(g), size(g)
  extent = map((s, v, n) -> ifelse(v == s, s * n, s * (n - 1) + v), s, v, n)
  shift = map((p, s, n) -> p ? s * (n - 1) / 2 : zero(s), proj, Tuple(s), n)
  GridGeometry(map((p, n) -> p ? 1 : n, proj, n); spacing=map((p, s, e) -> p ? e : s, proj, Tuple(s), Tuple(extent)),
               voxelsize=map((p, v, e) -> p ? e : v, proj, Tuple(v), Tuple(extent)),
               origin=Tuple(origin(g) + direction(g) * SVector(shift)), direction=direction(g), space=space(g))
end

# Cumulative operations keep every value at its voxel; computed on the data, so that arrays on GPUs
# use their own kernels instead of indexing the image element by element.
Base.accumulate(op, img::Tomogram; kw...) = rewrap(img, accumulate(op, img.data; kw...))
Base.cumsum(img::Tomogram; kw...) = rewrap(img, cumsum(img.data; kw...))
Base.cumsum(img::Tomogram{T,1}) where {T} = rewrap(img, cumsum(img.data))
Base.cumprod(img::Tomogram; kw...) = rewrap(img, cumprod(img.data; kw...))
Base.cumprod(img::Tomogram{T,1}) where {T} = rewrap(img, cumprod(img.data))

# Dropping dimensions of size 1 is indexing them with 1.
function Base.dropdims(img::Tomogram; dims)
  ds = dims isa Integer ? (Int(dims),) : Tuple(Int.(dims))
  all(d -> size(img, d) == 1, ds) || throw(ArgumentError("dropped dims must all be size 1"))
  img[ntuple(d -> d in ds ? 1 : Colon(), ndims(img))...]
end

# Rotations of 2D images by multiples of 90 degrees reorder the dimensions and reverse them.
Base.rotl90(img::Tomogram{T,2}) where {T} = reverse(permutedims(img, (2, 1)); dims=1)
Base.rotr90(img::Tomogram{T,2}) where {T} = reverse(permutedims(img, (2, 1)); dims=2)
Base.rot180(img::Tomogram{T,2}) where {T} = reverse(img)

# No grid describes the result: the plain array, as for parent(img).
Base.circshift(img::AbstractTomogram, s) = circshift(parent(img), s)
Base.circshift(img::AbstractTomogram, s::Real) = circshift(parent(img), s)
Base.circshift(img::AbstractTomogram, s::NTuple{N,Integer} where {N}) = circshift(parent(img), s)
Base.sort(img::AbstractTomogram; kw...) = sort(parent(img); kw...)
Base.sort(img::AbstractTomogram{T,1}; kw...) where {T} = sort(parent(img); kw...)
Base.diff(img::AbstractTomogram; kw...) = diff(parent(img); kw...)
Base.diff(img::AbstractTomogram{T,1}; kw...) where {T} = diff(parent(img); kw...)

# Reordering in place would move the values while the geometry and the axes stay.
reorder_error(f) = throw(ArgumentError("$f would move the values of an image while its geometry stays; use the " *
                                       "function without ! on the image (positions kept) or $f on parent(img)"))
Base.reverse!(img::AbstractTomogram; dims=:) = reorder_error("reverse!")
Base.reverse!(img::AbstractTomogram{T,1}; dims=:) where {T} = reorder_error("reverse!")
Base.reverse!(img::AbstractTomogram{T,1}, start::Integer) where {T} = reorder_error("reverse!")
Base.reverse!(img::AbstractTomogram{T,1}, start::Integer, stop::Integer) where {T} = reorder_error("reverse!")
Base.sort!(img::AbstractTomogram; kw...) = reorder_error("sort!")
Base.sort!(img::AbstractTomogram{T,1}; kw...) where {T} = reorder_error("sort!")
Base.circshift!(dest::AbstractTomogram, src, s) = reorder_error("circshift!")
Base.circshift!(dest::AbstractTomogram, src, s::NTuple{N,Integer} where {N}) = reorder_error("circshift!")
Base.circshift!(img::AbstractTomogram{T,1}, s::Integer) where {T} = reorder_error("circshift!")
Base.circshift!(dest::AbstractTomogram, src, s::Tuple{}) = reorder_error("circshift!")
