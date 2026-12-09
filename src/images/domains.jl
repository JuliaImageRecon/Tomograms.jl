# Domains: where the values of data lie, without the data. An image domain is a grid geometry with a
# named description of every dimension; a Tomogram is data on an image domain.

"""
    AbstractDomain

Supertype of domains: descriptions of where the values of an array lie, with named dimensions and a
size, without the values. [`ImageDomain`](@ref) is the domain of images; other packages define the
domains of their own data, such as measured data. Public, not exported.
"""
abstract type AbstractDomain end

# marks the construction of a domain from parts that are valid by construction (selections,
# permutations), which skips the checks
struct Unchecked end

# indices that keep the geometry: integers drop a dimension, ranges and colons keep it
const SliceIndex = Union{Integer,AbstractRange{<:Integer},Colon}

"""
    ImageDomain(geometry; axes=(x1=GridAxis(1), ..., xn=GridAxis(n)))

The domain of an image: the grid `geometry` with the axes of all dimensions, a `NamedTuple` from
the name of each dimension to its axis, in memory order. A [`GridAxis`](@ref)`(k)` marks index axis
`k` of the geometry; every grid axis appears once. Any other dimension is described by a vector
with one value per index (a [`NumericAxis`](@ref), a [`CategoricalAxis`](@ref) or any
`AbstractVector`), whose length is the size of that dimension. The size of a domain is thus known
without data. Default: only the grid axes, named `x1, x2, ...`.

The checks run here, once: a [`Tomogram`](@ref) on the domain only checks that its data has the
domain's size. Throws an `ArgumentError` if an entry of `axes` is neither a `GridAxis` nor a vector,
or if the grid axes are not `1` to `ndims(geometry)`, each once.

Indexing with integers, ranges and colons, also by name (`domain[time=3]`), gives the domain of the
selected part, as indexing an image does; a selection must keep a grid dimension. `permutedims`
and `reverse` work as for images, and `similar(ArrayType, domain)` allocates an image on the
domain. [`dims`](@ref) gives the names of the dimensions, [`axis`](@ref Tomograms.axis) the axis
of one, and [`dimnum`](@ref) the position of one.

# Example
```julia
g = GridGeometry((40, 40, 20); spacing=(1.0, 1.0, 2.0))
d = ImageDomain(g; axes=(contrast=CategoricalAxis(["tracer A", "tracer B"]),
                         x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                         time=NumericAxis(range(0, step=0.02, length=100); unit="s")))
size(d)                       # (2, 40, 40, 20, 100)
d[z=10, time=1:50]            # the domain of a slice in the first 50 frames
img = similar(Array{Float32}, d)
```
"""
struct ImageDomain{G<:AbstractGeometry,D<:NamedTuple} <: AbstractDomain
  geometry::G
  axes::D   # name => axis, in memory order
  ImageDomain(geometry::G, axes::D, ::Unchecked) where {G<:AbstractGeometry,D<:NamedTuple} =
    new{G,D}(geometry, axes)
end

# the keyword axes shadows Base.axes in the body
function ImageDomain(geometry::AbstractGeometry; axes::NamedTuple=default_axes(Val(ndims(geometry)), ndims(geometry)))
  Ns = ndims(geometry)
  for (name, a) in pairs(axes)
    a isa GridAxis || a isa AbstractVector ||
      throw(ArgumentError("axis $name must be a GridAxis or an AbstractVector, got $(typeof(a))"))
  end
  grid = [a.index for a in Tuple(axes) if a isa GridAxis]
  sort(grid) == 1:Ns ||
    throw(ArgumentError("every index axis 1 to $Ns of the geometry needs exactly one GridAxis in axes, got " *
                        "$(Tuple(grid))"))
  ImageDomain(geometry, axes, Unchecked())
end

"""
    domain(x)

The domain of `x`: for an image its [`ImageDomain`](@ref). Packages that define domains of their
own data add methods for their data types. Public, not exported.
"""
function domain end

geometry(d::ImageDomain) = d.geometry
dims(d::ImageDomain) = keys(d.axes)
namedaxes(d::ImageDomain) = d.axes
space(d::ImageDomain) = space(d.geometry)

Base.size(d::ImageDomain) = map(a -> a isa GridAxis ? size(d.geometry, a.index) : length(a), Tuple(d.axes))
Base.size(d::ImageDomain, k::Integer) = size(d)[k]
Base.ndims(d::ImageDomain) = length(d.axes)
Base.length(d::ImageDomain) = prod(size(d))
Base.axes(d::ImageDomain) = map(Base.OneTo, size(d))

Base.:(==)(a::ImageDomain, b::ImageDomain) = a.geometry == b.geometry && a.axes == b.axes
Base.isequal(a::ImageDomain, b::ImageDomain) = isequal(a.geometry, b.geometry) && isequal(a.axes, b.axes)
Base.hash(d::ImageDomain, h::UInt) = hash(d.axes, hash(d.geometry, hash(ImageDomain, h)))

"""
    isapprox(a::ImageDomain, b::ImageDomain; atol)

Whether the geometries are approximately equal (see `isapprox` for a `GridGeometry`) and the
dimensions have the same names, grid axes and values.
"""
Base.isapprox(a::ImageDomain, b::ImageDomain; kw...) = a.axes == b.axes && isapprox(a.geometry, b.geometry; kw...)

# selection: integers drop a dimension, ranges and colons keep it
function Base.getindex(d::ImageDomain, I::SliceIndex...)
  length(I) == ndims(d) || throw(ArgumentError("the domain has $(ndims(d)) dimensions, got $(length(I)) indices"))
  J = map((i, ax) -> i isa Colon ? ax : i, I, axes(d))
  all(map((i, ax) -> checkindex(Bool, ax, i), J, axes(d))) || throw(BoundsError(d, I))
  s = select(d, J)
  s === nothing && throw(ArgumentError("the selection keeps no grid dimension; a domain needs one"))
  s
end

function Base.getindex(d::ImageDomain; kwargs...)
  isempty(kwargs) && return d
  d[named_indices(d, kwargs)...]
end

# the domain of the selection J (no colons, within bounds); nothing if no grid dimension is left
function select(d::ImageDomain, J::Tuple)
  M = kept_gridcount(d.axes, J)
  M isa Val{0} && return nothing
  sd = griddims(d)
  keep = map(k -> !(J[k] isa Integer)::Bool, sd)
  ranges = map(k -> torange(J[k])::StepRange{Int,Int}, sd)
  ImageDomain(subgrid(d.geometry, ranges, keep, M), select_dims(d.axes, J, keep), Unchecked())
end

function Base.permutedims(d::ImageDomain, perm)
  p = Tuple(perm)
  length(p) == ndims(d) && isperm(p) ||
    throw(ArgumentError("$perm is no permutation of the $(ndims(d)) dimensions of the domain"))
  ImageDomain(d.geometry, NamedTuple{map(k -> keys(d.axes)[k], p)}(map(k -> d.axes[k], p)), Unchecked())
end

function Base.reverse(d::ImageDomain; dims=:)
  ds = dims isa Colon ? (1:ndims(d)) : dims
  d[ntuple(k -> k in ds ? (size(d, k):-1:1) : Colon(), ndims(d))...]
end

# the domain of a reduction over the dimensions ds: a reduced non-grid dimension keeps size 1 with
# the index 1:1, a reduced grid dimension becomes one voxel at the center of the grid
function reduce_domain(d::ImageDomain, ds)
  D = d.axes
  newdims = NamedTuple{keys(D)}(ntuple(k -> k in ds && !(D[k] isa GridAxis) ? Base.OneTo(1) : D[k], length(D)))
  ImageDomain(project(d.geometry, map(k -> k in ds, griddims(d))), newdims, Unchecked())
end

function Base.show(io::IO, d::ImageDomain)
  print(io, "ImageDomain(", Base.dims2string(size(d)), " in ", spacename(space(d)), " with dims ",
        join(dims(d), ", "), ")")
end
