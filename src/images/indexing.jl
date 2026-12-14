# Selections that keep the geometry: integers drop a dimension, ranges and colons keep it
# (SliceIndex, in domains.jl).

Base.getindex(img::Tomogram{T,N}, I::Vararg{SliceIndex,N}) where {T,N} = select(getindex, img, I)
Base.view(img::Tomogram{T,N}, I::Vararg{SliceIndex,N}) where {T,N} = select(view, img, I)

# Selection by name, with indices: img[x=10:20, time=3]. Unnamed dimensions are kept whole.
function Base.getindex(img::Tomogram; kwargs...)
  isempty(kwargs) && return img
  img[named_indices(img, kwargs)...]
end

function named_indices(img, kwargs)
  names = dims(img)
  for k in keys(kwargs)
    k in names || throw(ArgumentError("the image has no dimension $k; its dimensions are $(join(names, ", "))"))
    kwargs[k] isa SliceIndex ||
      throw(ArgumentError("dimension $k: indices are integers, ranges or colons, got $(repr(kwargs[k])); " *
                          "select by value with selectvalue"))
  end
  ntuple(d -> get(kwargs, names[d], Colon()), ndims(img))
end

"""
    selectvalue(img; name=value, ...)

The part of `img` at the given values of its named non-grid dimensions: the nearest coordinate on a
numeric axis, the equal label on a [`CategoricalAxis`](@ref) (see [`Tomograms.indexof`](@ref)).
Each selected dimension is dropped. Indexing with integers and ranges, `img[time=3]`, always means
indices. Throws an `ArgumentError` for a name that is no dimension of `img`, for a grid dimension,
and for a value that is not on the axis.

# Example
```julia
selectvalue(img; contrast="tracer B", time=1.5)
```
"""
function selectvalue(img::AbstractTomogram; kwargs...)
  D = namedaxes(img)
  names = keys(D)
  for k in keys(kwargs)
    k in names || throw(ArgumentError("the image has no dimension $k; its dimensions are $(join(names, ", "))"))
    D[k] isa GridAxis &&
      throw(ArgumentError("dimension $k is a grid axis, which has no values of its own; use index_to_world " *
                          "and world_to_index, or resample"))
  end
  img[valueindices(D, values(kwargs))...]
end

# the index of each dimension: that of the given value, or all; built from the names, so that it is inferred
@generated function valueindices(D::NamedTuple{names}, values::NamedTuple{given}) where {names,given}
  Expr(:tuple, (n in given ? :(indexof(D.$n, values.$n)) : :(Colon()) for n in names)...)
end

function select(f, img::Tomogram, I::Tuple)
  J = map((i, ax) -> i isa Colon ? ax : i, I, axes(img))
  data = f(img.data, J...)
  d = select(img.domain, J)
  d === nothing ? data : Tomogram(data, d, img.meta)
end

torange(i::Integer) = Int(i):1:Int(i)
torange(r::AbstractRange{<:Integer}) = StepRange{Int,Int}(r)

# The structure of a selection depends only on the types of the indices (integers drop a dimension),
# so it is computed from the types, and the result is inferred.
@generated function kept_gridcount(::NamedTuple{names,DT}, ::J) where {names,DT,J<:Tuple}
  M = count(d -> fieldtype(DT, d) <: GridAxis && !(fieldtype(J, d) <: Integer), 1:length(names))
  :(Val($M))
end

@generated function select_dims(D::NamedTuple{names,DT}, J::Tuple, keep::Tuple) where {names,DT}
  kept = [d for d in 1:length(names) if !(fieldtype(J, d) <: Integer)]
  vals = [fieldtype(DT, d) <: GridAxis ? :(renumber(D[$d], keep)) : :(D[$d][J[$d]]) for d in kept]
  :(NamedTuple{$(Tuple(names[kept]))}(($(vals...),)))
end

# the index of a kept grid axis among the kept ones, in the order of the original index axes
renumber(a::GridAxis, keep::Tuple) = GridAxis(count(k -> keep[k], 1:a.index))

Base.permutedims(img::Tomogram, perm) = Tomogram(permutedims(img.data, Tuple(perm)), permutedims(img.domain, perm), img.meta)

function Base.reverse(img::Tomogram; dims=:)
  ds = dims isa Colon ? (1:ndims(img)) : dims
  img[ntuple(d -> d in ds ? (size(img, d):-1:1) : Colon(), ndims(img))...]
end
