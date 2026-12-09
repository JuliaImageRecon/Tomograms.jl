"""
    AbstractTomogram{T,N}

Supertype of arrays that know where their voxels are. An image implements the `AbstractArray`
interface and the accessors `parent`, [`Tomograms.domain`](@ref) and [`meta`](@ref);
[`geometry`](@ref), [`dims`](@ref) and [`axis`](@ref Tomograms.axis) follow from the domain.
Functions of this package use only these, never the fields of an image type.
"""
abstract type AbstractTomogram{T,N} <: AbstractArray{T,N} end

"""
    Tomogram(data, domain::ImageDomain; meta=(;))
    Tomogram(data, geometry; axes=(x1=GridAxis(1), ..., dim_d=Base.OneTo(n), ...), meta=(;))

A tomographic image: an array `data` on an [`ImageDomain`](@ref), the grid `geometry` with the axes
of all dimensions. The second form builds the domain from `geometry` and `axes`.

* `axes`: a `NamedTuple` from the name of each dimension of `data` to its axis, in order. A
  [`GridAxis`](@ref)`(k)` marks index axis `k` of the geometry; every grid axis appears once. Any
  other dimension is described by a vector with one value per index: a [`NumericAxis`](@ref)
  (ordered coordinates with a unit), a [`CategoricalAxis`](@ref) (labels), or any
  `AbstractVector`. The names are part of the type. Default: the grid axes `x1, x2, ...` first, then `dim_d = Base.OneTo(n)` for further
  dimensions. An entry `nothing` is replaced by `Base.OneTo(n)`.
* `meta`: stored and returned by [`meta`](@ref); this package does not read it.

Operations that keep every voxel at its position give a `Tomogram` with the dimensions and the
metadata of `img`:

* indexing and `view` with integers, ranges and colons, also by name (`img[time=3]`), as long as a
  grid dimension is left; the geometry is the selected part of the grid;
* `reverse`, with a geometry whose direction is flipped;
* `permutedims`, `map` and broadcasting, with the same geometry. A broadcast whose result has
  another size than the image gives a plain array.

Other indices, such as vectors and logical masks, give a plain array. `map` and broadcasting with
several images need them in one space and on the same grid; `map` also needs all arguments of the
same size. `parent(img)` is the array, on whatever device it lives.

Throws an `ArgumentError` or a `DimensionMismatch` if `axes` does not fit the data and the geometry,
and a `DimensionMismatch` if the data does not have the size of the domain.

# Example
```julia
g = GridGeometry((40, 40, 20); spacing=(1.0, 1.0, 2.0))
img = Tomogram(rand(Float32, 2, 40, 40, 20, 100), g;
                   axes=(contrast=CategoricalAxis(["tracer A", "tracer B"]),
                         x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                         time=NumericAxis(range(0, step=0.02, length=100); unit="s")))
img[contrast=2, time=51]                    # by index: a 40x40x20 Tomogram on g
selectvalue(img; contrast="tracer B", time=1.0)   # the same, by value
```
"""
struct Tomogram{T,N,A<:AbstractArray{T,N},Dm<:ImageDomain,M} <: AbstractTomogram{T,N}
  data::A
  domain::Dm
  meta::M
  function Tomogram(data::A, domain::Dm, meta::M) where {T,N,A<:AbstractArray{T,N},Dm<:ImageDomain,M}
    checksize(data, domain)
    new{T,N,A,Dm,M}(data, domain, meta)
  end
end

Tomogram(data::AbstractArray, domain::ImageDomain; meta=NamedTuple()) = Tomogram(data, domain, meta)

# the keyword axes shadows Base.axes in the body
function Tomogram(data::AbstractArray, geometry::AbstractGeometry;
                  axes::NamedTuple=default_axes(Val(ndims(geometry)), ndims(data)), meta=NamedTuple())
  N = ndims(data)
  length(axes) == N || throw(ArgumentError("axes needs one entry per dimension of the data ($N), got $(length(axes))"))
  # fill the default index vectors of non-grid dimensions
  filled = NamedTuple{keys(axes)}(map((a, n) -> a === nothing ? Base.OneTo(n) : a, Tuple(axes), size(data)))
  Tomogram(data, ImageDomain(geometry; axes=filled), meta)
end

function checksize(data::AbstractArray, domain::ImageDomain)
  ndims(data) == ndims(domain) ||
    throw(DimensionMismatch("the data has $(ndims(data)) dimensions, the domain $(ndims(domain))"))
  for (d, (name, a)) in enumerate(pairs(namedaxes(domain)))
    n = size(domain, d)
    size(data, d) == n && continue
    what = a isa GridAxis ? "index axis $(a.index) of the geometry" : "axis $name"
    throw(DimensionMismatch("dimension $d ($name) of the data has size $(size(data, d)), $what $n"))
  end
  nothing
end

Base.parent(img::Tomogram) = img.data

"""
    geometry(img)

The geometry of the grid dimensions of `img`.
"""
geometry(img::AbstractTomogram) = geometry(domain(img))

"""
    dims(x)

The names of the dimensions of an image or a domain, in memory order, as a tuple of `Symbol`s.
"""
dims(x::AbstractTomogram) = dims(domain(x))
namedaxes(x::AbstractTomogram) = namedaxes(domain(x))

"""
    axis(x, name::Symbol)
    axis(x, d::Integer)

The axis of the dimension `name`, or of dimension `d`, of an image or a domain: a
[`GridAxis`](@ref) for a grid dimension, the vector of values (a [`NumericAxis`](@ref), a
[`CategoricalAxis`](@ref) or any `AbstractVector`) for the others. Throws an `ArgumentError` if
there is no such dimension.
"""
function axis(x::Union{AbstractTomogram,ImageDomain}, name::Symbol)
  A = namedaxes(x)
  haskey(A, name) || throw(ArgumentError("no dimension $name; the dimensions are $(join(keys(A), ", "))"))
  A[name]
end
function axis(x::Union{AbstractTomogram,ImageDomain}, d::Integer)
  1 <= d <= ndims(x) || throw(ArgumentError("no dimension $d; there are $(ndims(x))"))
  namedaxes(x)[d]
end

"""
    dimnum(x, name::Symbol)
    dimnum(x, names::Tuple)

The position of the dimension `name` of an image or a domain, or the positions of several. For
functions that take dimensions by position, such as `sum(img; dims=dimnum(img, :time))` or
`dropdims(img; dims=dimnum(img, (:z, :time)))`. Throws an `ArgumentError` if there is no such
dimension.
"""
function dimnum(x::Union{AbstractTomogram,ImageDomain}, name::Symbol)
  k = findfirst(==(name), dims(x))
  k === nothing && throw(ArgumentError("no dimension $name; the dimensions are $(join(dims(x), ", "))"))
  k
end
dimnum(x::Union{AbstractTomogram,ImageDomain}, names::Tuple{Vararg{Symbol}}) = map(n -> dimnum(x, n), names)


"""
    meta(img)

The metadata of `img`.
"""
meta(img::Tomogram) = img.meta

domain(img::Tomogram) = img.domain

"""
    withmeta(img, meta)

`img` with the metadata `meta` instead of its own, without copying the data.
"""
withmeta(img::Tomogram, meta) = Tomogram(img.data, img.domain, meta)


"""
    griddims(img)

The array dimensions of the index axes `1, 2, ...` of the geometry of `img`: `griddims(img)[k]`
is the dimension marked `GridAxis(k)`.
"""
griddims(x::Union{AbstractTomogram,ImageDomain}) = ntuple(k -> griddim(Tuple(namedaxes(x)), k), Val(ndims(geometry(x))))

function griddim(D::Tuple, k)
  for d in eachindex(D)
    a = D[d]
    a isa GridAxis && a.index == k && return d
  end
  throw(ArgumentError("no dimension is index axis $k of the geometry"))
end

space(img::AbstractTomogram) = space(geometry(img))

# the same image description around other data of the same shape
rewrap(img::Tomogram, data) = Tomogram(data, img.domain, img.meta)

Base.size(img::Tomogram) = size(img.data)
Base.IndexStyle(::Type{<:Tomogram{T,N,A}}) where {T,N,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(img::Tomogram{T,N}, I::Vararg{Int,N}) where {T,N} = img.data[I...]
Base.@propagate_inbounds Base.getindex(img::Tomogram, i::Int) = img.data[i]
Base.@propagate_inbounds Base.setindex!(img::Tomogram{T,N}, v, I::Vararg{Int,N}) where {T,N} =
  (img.data[I...] = v; img)
Base.@propagate_inbounds Base.setindex!(img::Tomogram, v, i::Int) = (img.data[i] = v; img)

# Without a size, similar has the axes of img: the same voxels on the same grid. With a size, the
# positions of the voxels are unknown (a permutation, a reduction, a concatenation), so the result
# is an array like the data, on its device, for the generic functions of Base and other packages.
Base.similar(img::Tomogram, ::Type{S}) where {S} = rewrap(img, similar(img.data, S))
Base.similar(img::Tomogram, ::Type{S}, dims::Dims) where {S} = similar(img.data, S, dims)

"""
    similar(img, T, grid::GridGeometry)

An uninitialized [`Tomogram`](@ref) with element type `T` on `grid`, with the dimensions and the
metadata of `img`: its grid dimensions have the size of `grid`, its other dimensions that of `img`.
The data is an array like the data of `img`, on the same device. `grid` needs as many index
dimensions as the geometry of `img`; throws an `ArgumentError` otherwise.

`similar(img)` and `similar(img, T)` give an image on the grid of `img`. `similar(img, T, dims)`
with a size gives an array like the data of `img`, since the size alone does not place the voxels.
"""
function Base.similar(img::AbstractTomogram, ::Type{S}, grid::GridGeometry) where {S}
  ndims(grid) == ndims(geometry(img)) ||
    throw(ArgumentError("the grid has $(ndims(grid)) index dimensions, the geometry of the image $(ndims(geometry(img)))"))
  d = ImageDomain(grid, namedaxes(img), Unchecked())
  Tomogram(similar(parent(img), S, size(d)), d, meta(img))
end

"""
    similar(ArrayType, domain::ImageDomain)

An uninitialized [`Tomogram`](@ref) on `domain`, with data of the array type `ArrayType` (such as
`Array{Float32}` or a GPU array type) and no metadata.
"""
Base.similar(::Type{A}, d::ImageDomain) where {A<:AbstractArray} = Tomogram(similar(A, size(d)), d, NamedTuple())
Base.copy(img::Tomogram) = rewrap(img, copy(img.data))

# map is elementwise, so every value stays at its voxel; with several arguments it is broadcasting
# without the expansion of dimensions
Base.map(f, img::Tomogram) = rewrap(img, map(f, img.data))
function Base.map(f, img::Tomogram, rest::AbstractArray...)
  all(a -> size(a) == size(img), rest) ||
    throw(DimensionMismatch("map needs arguments of the same size, got $(size(img)) and $(map(size, rest))"))
  f.(img, rest...)
end
# resolves the ambiguity with the method of StaticArrays for a static second argument
Base.map(f, img::Tomogram, a::StaticArray, rest::AbstractArray...) = invoke(map, Tuple{Any,Tomogram,Vararg{AbstractArray}}, f, img, a, rest...)

Adapt.adapt_structure(to, img::Tomogram) = rewrap(img, adapt(to, img.data))

function Base.summary(io::IO, img::Tomogram)
  print(io, Base.dims2string(size(img)), " Tomogram{", eltype(img), "} in ", spacename(space(img)),
        " with dims ", join(dims(img), ", "))
end
