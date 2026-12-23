"""
    AbstractGeometry

Supertype of geometries: maps between voxel indices and positions in a coordinate space. A geometry
implements `size`, `ndims`, [`index_to_world`](@ref), [`world_to_index`](@ref) and [`space`](@ref).
Images take any `AbstractGeometry`. Indexing images needs [`Tomograms.subgrid`](@ref);
[`resample`](@ref) needs a [`GridGeometry`](@ref).
"""
abstract type AbstractGeometry end

"""
    GridGeometry(size; spacing=(1, ..., 1), voxelsize=spacing, origin=zeros(W), center=nothing,
                 direction=first N axes, space=DefaultSpace(), eltype=nothing)

A regular grid of `size` voxels (`N` index dimensions) in a coordinate space with `W >= N`
dimensions. Positions in the space are called world coordinates. Voxel `i` (1-based) has its center
at

    x = origin + direction * (spacing .* (i .- 1))

* `spacing`: the distance between voxel centers along each index axis. Default 1. It must be
  positive; on an axis with one voxel it may be 0. There it moves no voxel center, but it is the
  default of `voxelsize` and scales the fractional indices of [`world_to_index`](@ref).
* `voxelsize`: the extent of a voxel along each index axis, such as the thickness of a slice.
  Default: the spacing. It may differ from the spacing, for slices with gaps or overlap. It may be 0
  only on an axis with one voxel. [`fov`](@ref) and `in` use it and throw if it is 0.
  `isapprox` compares it, `g[inds...]` keeps it, and [`transform_geometry`](@ref) multiplies it
  by the length the transform gives the direction column. The resamplers of this package do not use it (see [`LinearResampler`](@ref)).
* `origin`: the center of the first voxel, of length `W`. Default 0.
* `center`: instead of `origin`, the center of the grid ([`fov_center`](@ref)).
* `direction`: a `W × N` matrix. Its columns are the unit directions of the index axes in the
  space. Default: the first `N` axes of the space. The columns must be orthonormal, so a grid can
  be rotated or reflected, never sheared. A flipped axis is a column with the opposite sign.
* `space`: the coordinate space of origin and direction (an [`AbstractSpace`](@ref)).
* `eltype`: the floating-point type of spacing, voxel size, origin and direction. Without it, the
  type is the promotion of the floating-point types among `spacing`, `voxelsize`, `origin`,
  `center` and `direction`. Integers and defaults do not count. Without any floating-point
  argument it is `Float64`.

`W` is the length of `origin` or `center`, or the number of rows of `direction`. `W > N` describes
a grid of lower dimension in a larger space, such as a slice of a 3D volume (see `g[inds...]` and
[`Tomograms.subgrid`](@ref)). The package never converts the lengths of a geometry: all geometries
that meet must use the same unit. A value of `-0.0` in spacing, voxel size, origin or direction is
stored as `0.0`.

Throws an `ArgumentError` for:

* sizes that are not positive;
* spacings or voxel sizes that are negative, not finite, or 0 on an axis with more than one voxel;
* `spacing` or `voxelsize` with other than `N` entries;
* a non-finite origin, or both `origin` and `center`;
* a space with fewer dimensions than the grid (`W < N`);
* an `eltype` that is not a floating-point type;
* a direction whose columns are not orthonormal to within `64 * eps(Float32)`, so that directions
  stored in `Float32` pass.

Throws a `DimensionMismatch` if `direction` is not `W × N`.

# Example
```julia
g = GridGeometry((64, 64, 32); spacing=(0.5, 0.5, 1.0), origin=(-15.75, -15.75, -15.5), space=LPS())
index_to_world(g, (1, 1, 1))                # the origin
fov_center(g)                               # (0, 0, 0)
```
"""
struct GridGeometry{N,W,T<:AbstractFloat,S,L} <: AbstractGeometry
  size::NTuple{N,Int}
  spacing::SVector{N,T}
  voxelsize::SVector{N,T}
  origin::SVector{W,T}
  direction::SMatrix{W,N,T,L}
  space::S

  function GridGeometry{N,W,T,S,L}(size, spacing, voxelsize, origin, direction, space) where {N,W,T,S,L}
    # -0.0 becomes 0.0, so that equal grids compare equal (flipping a direction column negates zeros)
    spacing, voxelsize = spacing .+ zero(T), voxelsize .+ zero(T)
    origin, direction = origin .+ zero(T), direction .+ zero(T)
    W >= N || throw(ArgumentError("a grid of $N index dimensions needs a space of at least $N dimensions, got $W"))
    all(>(0), size) || throw(ArgumentError("size must be positive, got $size"))
    # 0 only on an axis with one voxel, where no distance between centers exists
    valid(v, n) = isfinite(v) && (v > 0 || (iszero(v) && n == 1))
    all(map(valid, Tuple(spacing), size)) ||
      throw(ArgumentError("spacing must be positive and finite (0 only on an axis with one voxel), got " *
                          "$(Tuple(spacing))" *
                          (any(<(0), spacing) ? "; a flipped axis is a direction column with the opposite sign" : "")))
    all(map(valid, Tuple(voxelsize), size)) ||
      throw(ArgumentError("voxelsize must be positive and finite (0 only on an axis with one voxel), got " *
                          "$(Tuple(voxelsize))"))
    all(isfinite, origin) || throw(ArgumentError("origin must be finite, got $(Tuple(origin))"))
    D = SMatrix{W,N,Float64}(direction)
    maximum(abs, D' * D - I) <= 64 * eps(Float32) ||
      throw(ArgumentError("the columns of direction must be orthonormal (rotations and reflections only), " *
                          "got $direction"))
    new{N,W,T,S,L}(size, spacing, voxelsize, origin, direction, space)
  end
end

function GridGeometry(size::NTuple{N,Integer}; spacing=nothing, voxelsize=nothing, origin=nothing, center=nothing,
                      direction=nothing, space=DefaultSpace(), eltype=nothing) where {N}
  origin === nothing || center === nothing || throw(ArgumentError("give origin or center, not both"))
  spacing === nothing || length(spacing) == N ||
    throw(ArgumentError("spacing needs $N entries, got $(length(spacing))"))
  voxelsize === nothing || length(voxelsize) == N ||
    throw(ArgumentError("voxelsize needs $N entries, got $(length(voxelsize))"))
  W = origin !== nothing ? length(origin) : center !== nothing ? length(center) :
      direction !== nothing ? Base.size(direction, 1) : N
  T = grid_eltype(eltype, spacing, voxelsize, origin, center, direction)
  sp = spacing === nothing ? ones(SVector{N,T}) : SVector{N,T}(Tuple(spacing))
  vs = voxelsize === nothing ? sp : SVector{N,T}(Tuple(voxelsize))
  D = direction === nothing ? SMatrix{W,N,T}(ntuple(k -> T((k - 1) % W == div(k - 1, W)), W * N)) :
      SMatrix{W,N,T}(direction)
  o = origin !== nothing ? SVector{W,T}(Tuple(origin)) :
      center !== nothing ? SVector{W,T}(Tuple(center)) - D * (sp .* (SVector{N,T}(size) .- one(T)) ./ 2) :
      zeros(SVector{W,T})
  GridGeometry{N,W,T,typeof(space),W * N}(Int.(size), sp, vs, o, D, space)
end

# The element type of a grid: the one given, else the promotion of the floating-point types among the
# arguments given (integers and defaults do not count), else Float64. On types only, so that it is inferred.
grid_eltype(::Type{T}, args...) where {T<:AbstractFloat} = T
grid_eltype(T, args...) = throw(ArgumentError("eltype must be a floating-point type, got $T"))
function grid_eltype(::Nothing, args...)
  T = promote_type(map(given_float, args)...)
  T === Union{} ? Float64 : T
end

given_float(::Nothing) = Union{}
given_float(x) = float_part(promoted_eltype(x))
promoted_eltype(x::Tuple) = promote_type(map(typeof, x)...)
promoted_eltype(x) = Base.eltype(x)
float_part(::Type{T}) where {T} = T <: AbstractFloat ? T : Union{}

Base.size(g::GridGeometry) = g.size
Base.size(g::GridGeometry, d::Integer) = g.size[d]
Base.ndims(::GridGeometry{N}) where {N} = N
Base.eltype(::GridGeometry{N,W,T}) where {N,W,T} = T

"""
    worlddims(g)

The number of dimensions of the space of `g`: `ndims(g)` for a full grid, more for a slice.
"""
worlddims(::GridGeometry{N,W}) where {N,W} = W

"""
    spacing(g)

The distance between voxel centers along each index axis of `g`; it may be 0 on an axis with one
voxel (see [`GridGeometry`](@ref)).
"""
spacing(g::GridGeometry) = g.spacing

"""
    voxelsize(g)

The extent of the voxels of `g` along each index axis: of the region a voxel stands for, such as
the thickness of a slice. By default it is the spacing; it may be 0 on an axis with one voxel. It
sets the outer boundary of the grid ([`fov`](@ref), `in`), not the positions of the voxels (see
[`GridGeometry`](@ref)).
"""
voxelsize(g::GridGeometry) = g.voxelsize

"""
    origin(g)

The center of the first voxel of `g`, in its space.
"""
origin(g::GridGeometry) = g.origin

"""
    direction(g)

The `W × N` matrix whose columns are the unit directions of the index axes of `g` in its space.
"""
direction(g::GridGeometry) = g.direction

"""
    space(g)

The coordinate space of a geometry, or of the geometry of an image.
"""
space(g::GridGeometry) = g.space

"""
    index_to_world(g, i)

The position of the (possibly fractional) voxel index `i` of `g` in its space, as an `SVector`.
Integer indices give voxel centers.
"""
@inline index_to_world(g::GridGeometry{N,W,T}, i) where {N,W,T} =
  g.origin + g.direction * (g.spacing .* (SVector{N,T}(Tuple(i)) .- one(T)))

"""
    world_to_index(g, x)

The continuous voxel index of the position `x` in the space of `g`: the inverse of
[`index_to_world`](@ref), except along an axis with spacing 0 (one voxel), where the index is 1
wherever `x` lies. For a grid of lower dimension than its space (a slice), `x` is first projected
onto the plane of the grid.
"""
@inline world_to_index(g::GridGeometry{N,W,T}, x) where {N,W,T} =
  map((d, s) -> ifelse(iszero(s), zero(T), d / s) + one(T),
      g.direction' * (SVector{W,T}(Tuple(x)) - g.origin), g.spacing)

"""
    affine(g)

The `(W + 1) × (N + 1)` matrix of [`index_to_world`](@ref) in homogeneous coordinates: `affine(g) *
[i; 1] == [x; 1]` for the 1-based index `i` and the position `x`.
"""
function affine(g::GridGeometry{N,W,T}) where {N,W,T}
  M = g.direction * Diagonal(g.spacing)
  c = g.origin - M * ones(SVector{N,T})
  top = hcat(M, c)
  bottom = hcat(zeros(SMatrix{1,N,T}), SMatrix{1,1,T}(1))
  vcat(top, bottom)
end

"""
    fov(g)

The extent of the grid along each index axis, from the outer edge of the first voxel to the outer
edge of the last: `spacing .* (size .- 1) .+ voxelsize`, computed as `spacing .* size` along axes
whose voxel size is the spacing. Throws an `ArgumentError` if a voxel size is 0.
"""
function fov(g::GridGeometry{N,W,T}) where {N,W,T}
  check_voxelsize(g, "`fov`")
  # spacing * size where the voxel size is the spacing, with one rounding
  map((s, v, n) -> ifelse(v == s, s * n, s * (n - 1) + v), g.spacing, g.voxelsize, SVector{N,T}(g.size))
end

# operations that need the region of the voxels refuse a voxel size of 0
check_voxelsize(g, what) =
  any(iszero, voxelsize(g)) &&
    throw(ArgumentError("$what needs a positive voxel size along every index axis, got $(Tuple(voxelsize(g))); " *
                        "give the grid a positive `voxelsize`"))

"""
    fov_center(g)

The position of the center of the grid in its space.
"""
fov_center(g::GridGeometry{N,W,T}) where {N,W,T} = index_to_world(g, (SVector{N,T}(g.size) .+ one(T)) ./ 2)

"""
    axiscoords(g, d)

The coordinates of the voxel centers along index axis `d`, as a range, for an axis that runs along
axis `d` of the space (column `d` of the direction is the unit vector `e_d`). Packages that take
coordinate vectors per axis, such as ImagePhantoms.jl, use it for axis-aligned grids. Throws an
`ArgumentError` for any other axis, also a flipped one (`-e_d`).
"""
function axiscoords(g::GridGeometry{N,W,T}, d::Integer) where {N,W,T}
  1 <= d <= min(N, W) || throw(ArgumentError("the grid has no index axis $d along an axis of its space"))
  e = SVector{W,T}(ntuple(k -> T(k == d), W))
  g.direction[:, d] == e ||
    throw(ArgumentError("index axis $d of the grid does not run along axis $d of its space; use index_to_world"))
  range(g.origin[d]; step=g.spacing[d], length=g.size[d])
end

"""
    isapprox(a::GridGeometry, b::GridGeometry; atol=default_atol(a))

Whether `a` and `b` describe the same voxels: the same size and space, and voxel sizes and voxel
centers that agree to within `atol`. Only `atol` is accepted.

* The centers are compared at the corners of the grid, which determine an affine grid completely.
  Along an axis with one voxel, neither the spacing nor the direction column moves a center, so
  they are not compared there.
* `atol` is a length. Its default is a thousandth of the smallest positive spacing of `a`, else of
  its smallest positive voxel size, else `sqrt(eps(T))`. Because the default comes from `a`,
  `isapprox(a, b)` and `isapprox(b, a)` can differ.
"""
function Base.isapprox(a::GridGeometry{N,W}, b::GridGeometry; atol=default_atol(a)) where {N,W}
  (size(a) == size(b) && worlddims(b) == W && space(a) == space(b)) || return false
  all(map((u, v) -> abs(u - v) <= atol, voxelsize(a), voxelsize(b))) || return false
  for c in CartesianIndices(ntuple(_ -> 2, N))
    i = ntuple(d -> c[d] == 1 ? 1 : size(a, d), N)
    sqrt(sum(abs2, index_to_world(a, i) - index_to_world(b, i))) <= atol || return false
  end
  true
end

# a thousandth of the smallest positive spacing, else of the smallest positive voxel size, else sqrt(eps)
function default_atol(g::GridGeometry{N,W,T}) where {N,W,T}
  smallest(v) = minimum(map(x -> x > 0 ? x : T(Inf), v))
  s, v = smallest(spacing(g)), smallest(voxelsize(g))
  isfinite(s) ? T(1e-3) * s : isfinite(v) ? T(1e-3) * v : sqrt(eps(T))
end

"""
    in(x, g::GridGeometry)

Whether the position `x` lies within the outer boundary of the voxels of `g`: at most half a voxel
size beyond the outermost voxel centers along every index axis.

* Positions in gaps between voxels (a voxel size below the spacing) count as inside.
* For a grid of lower dimension than its space (a slice), `x` is projected onto the plane of the
  grid; its distance from the plane is not checked.
* The resamplers of this package read only up to half a spacing beyond the outermost centers. With
  a voxel size above the spacing, a position can be in `g` and still get the `fillvalue` of
  [`resample`](@ref).

Throws an `ArgumentError` if a voxel size is 0.
"""
function Base.in(x, g::GridGeometry{N,W,T}) where {N,W,T}
  check_voxelsize(g, "`x in g`")
  # the distance from the first voxel center along each index axis
  t = g.direction' * (SVector{W,T}(Tuple(x)) - g.origin)
  all(1:N) do k
    s, v, n = g.spacing[k], g.voxelsize[k], size(g, k)
    # in voxel indices, as the resampling kernels check (0.5 <= i <= n + 0.5 where v == s)
    s > 0 ? (h = v / (2s); i = t[k] / s + 1; 1 - h <= i <= n + h) : abs(t[k]) <= v / 2
  end
end

Base.CartesianIndices(g::GridGeometry) = CartesianIndices(size(g))

Base.getindex(g::GridGeometry{N}, inds::Vararg{Union{Integer,AbstractRange{<:Integer},Colon},N}) where {N} =
  subgrid(g, inds)

"""
    g[inds...]
    subgrid(g, inds)

The geometry of the voxels `inds` of `g`, with one entry per index dimension. Every selected voxel
keeps its position in the space.

* An integer drops the dimension, with its spacing and voxel size. The space stays, so the result
  may be a slice in a space of more dimensions.
* A range keeps the dimension. The origin moves to the first selected voxel, and the spacing is
  scaled by the absolute step (not for a range of one voxel). The voxel size is kept, so a step
  above 1 can leave gaps between the voxels. A negative step flips the direction column.
* A colon keeps the dimension as it is. A range such as `3:3` keeps an axis with one voxel.

Throws a `BoundsError` for indices outside the grid and an `ArgumentError` for an empty range or
indices that are not integers, integer ranges or colons.
"""
function subgrid(g::GridGeometry{N}, I::Tuple) where {N}
  length(I) == N || throw(ArgumentError("need $N indices, got $(length(I))"))
  inds = map((i, n) -> i isa Colon ? (1:n) : i, I, size(g))
  for (d, r) in enumerate(inds)
    if r isa Integer
      1 <= r <= size(g, d) || throw(BoundsError(g, inds))
    elseif r isa AbstractRange{<:Integer}
      isempty(r) && throw(ArgumentError("an empty range selects no voxels along dimension $d"))
      (1 <= minimum(r) && maximum(r) <= size(g, d)) || throw(BoundsError(g, inds))
    else
      throw(ArgumentError("indices of a grid are integers or integer ranges, got $(typeof(r))"))
    end
  end
  ranges = map(r -> r isa Integer ? (Int(r):1:Int(r)) : StepRange{Int,Int}(r), inds)
  subgrid(g, ranges, map(r -> !(r isa Integer), inds), Val(count_ranges(inds...)))
end

count_ranges() = 0
count_ranges(::Integer, rest...) = count_ranges(rest...)
count_ranges(_, rest...) = 1 + count_ranges(rest...)

# The subgrid of the checked ranges, keeping the index axes where keep is true (M of them). Every
# index axis has a range of one type, so that the result is inferred also when which axes are kept
# is only known at run time.
function subgrid(g::GridGeometry{N,W,T}, ranges::NTuple{N,StepRange{Int,Int}}, keep::NTuple{N,Bool},
                 ::Val{M}) where {N,W,T,M}
  kept = ntuple(Val(M)) do k
    n = 0
    for d in 1:N
      n += keep[d]
      keep[d] && n == k && return d
    end
    throw(ArgumentError("keep selects fewer than $M index axes"))
  end
  sz = map(d -> length(ranges[d]), kept)
  # a range of one voxel keeps the spacing: there is no step between its voxels
  sp = SVector{M,T}(map(d -> length(ranges[d]) == 1 ? g.spacing[d] : g.spacing[d] * abs(step(ranges[d])), kept))
  vs = SVector{M,T}(map(d -> g.voxelsize[d], kept))
  D = SMatrix{W,M,T}(ntuple(i -> sign(step(ranges[kept[div(i - 1, W) + 1]])) *
                                  g.direction[mod(i - 1, W) + 1, kept[div(i - 1, W) + 1]], Val(W * M)))
  GridGeometry{M,W,T,typeof(g.space),W * M}(sz, sp, vs, index_to_world(g, map(first, ranges)), D, g.space)
end

function Base.show(io::IO, ::MIME"text/plain", g::GridGeometry{N,W,T}) where {N,W,T}
  aligned = g.direction == SMatrix{W,N,T}(ntuple(k -> T((k - 1) % W == div(k - 1, W)), W * N))
  println(io, "GridGeometry ", join(g.size, "x"), " in ", spacename(g.space), " (", W, "D)")
  println(io, "  spacing:   ", Tuple(g.spacing))
  g.voxelsize == g.spacing || println(io, "  voxelsize: ", Tuple(g.voxelsize))
  println(io, "  origin:    ", Tuple(g.origin))
  print(io, "  direction: ", aligned ? "axis-aligned" : string(Matrix(g.direction)))
end
