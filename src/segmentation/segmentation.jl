"""
    AbstractSegmentation{T,N}

Supertype of segmentations: images whose values say which segments a voxel belongs to. A
segmentation implements the interface of [`AbstractTomogram`](@ref), [`segments`](@ref) and
[`segment`](@ref). [`addsegment`](@ref), [`removesegment`](@ref), selections that keep the segments
and [`resample`](@ref) with segments are methods for [`Segmentation`](@ref); other subtypes add
their own.
"""
abstract type AbstractSegmentation{T,N} <: AbstractTomogram{T,N} end

"""
    Segment(name, layer, value, meta=NamedTuple())

A segment of a [`Segmentation`](@ref): the voxels whose label is `value` in layer `layer`.

* `name`: the name; [`Segmentation`](@ref) requires names to be unique.
* `layer`: the index along the [`LayerAxis`](@ref) dimension of the segmentation; 1 without one.
* `value`: the label of the segment in its layer; [`Segmentation`](@ref) requires at least 1.
  `Segmentation(geometry)` fills the labels with 0, `removesegment` writes 0, and `addsegment` treats
  0 as free.
* `meta`: stored and returned; this package does not read it.

`Segment` itself checks nothing; [`Segmentation`](@ref) checks its segments.
"""
struct Segment{M}
  name::String
  layer::Int
  value::Int
  meta::M
end
Segment(name::AbstractString, layer::Integer, value::Integer, meta=NamedTuple()) =
  Segment(String(name), Int(layer), Int(value), meta)

function Base.show(io::IO, s::Segment)
  print(io, "Segment(", repr(s.name), ", layer ", s.layer, ", value ", s.value)
  s.meta == NamedTuple() || print(io, ", ", repr(s.meta))
  print(io, ")")
end

"""
    LayerAxis(n)

Marks the layer dimension of a [`Segmentation`](@ref). Each layer is one label map over the grid,
and a segment lies in one layer. [`addsegment`](@ref) puts overlapping segments into different
layers and adds this dimension when it needs a second layer. It is an `AbstractVector` of the layer
numbers `1:n`. A segmentation has at most one such dimension.
"""
struct LayerAxis <: AbstractVector{Int}
  n::Int
end
Base.size(a::LayerAxis) = (a.n,)
Base.@propagate_inbounds Base.getindex(a::LayerAxis, i::Int) = (@boundscheck checkbounds(a, i); i)
Base.getindex(a::LayerAxis, r::AbstractRange{<:Integer}) = (@boundscheck checkbounds(a, r); LayerAxis(length(r)))

"""
    Segmentation(labels, names)
    Segmentation(labels, segments)
    Segmentation(geometry; eltype=UInt8)

Segments on a grid, stored as label maps: `labels` is an [`AbstractTomogram`](@ref) of integers on
the grid, and a segment is the set of voxels whose label is its value in its layer (see
[`Segment`](@ref)). Several label maps over the same grid, for segments that overlap, are layers
along a dimension marked by a [`LayerAxis`](@ref). Other non-grid dimensions are allowed, such as
time; a segment is the same object in every frame and may be empty in some.

* `names`: a vector of segment names, for labels without layers; the segment `names[k]` has the
  value `k`. Throws an `ArgumentError` if a label is negative or larger than `length(names)`.
* `segments`: a vector of [`Segment`](@ref)s. The labels are not checked: values without a segment
  stay in the array, and [`addsegment`](@ref) counts their voxels as taken.
* `geometry`: an empty segmentation, all labels 0 and no segments, on the grid `geometry`, with
  labels of type `eltype` in an `Array`.

A segmentation is an image of its labels: [`geometry`](@ref), [`dims`](@ref),
[`axis`](@ref Tomograms.axis), [`meta`](@ref) and `parent` are those of `labels`.

* Indexing with integers, ranges and colons, also by name, gives a segmentation with the segments
  of the selected layers. `dropdims`, `permutedims`, `reverse` and the `rot*` functions keep the
  segments too.
* [`resample`](@ref) keeps the segments. It needs a resampler that keeps integer labels, such as
  [`NearestResampler`](@ref), the default. `LinearResampler` and `BSplineResampler` throw an
  `ArgumentError`.
* Broadcasting, `map` and reductions give a plain [`Tomogram`](@ref) of the result: labels are not
  quantities to compute with. `seg .== 2` is an image of `Bool`.
* [`segment`](@ref) gives the mask of a segment; [`addsegment`](@ref) and [`removesegment`](@ref)
  give a segmentation with one segment more or less.

Throws an `ArgumentError` if names repeat, if two segments have the same layer and value, if a value
is not between 1 and the largest value of the label type, if a layer does not exist, or if `labels`
has more than one `LayerAxis`.

# Example
```julia
g = GridGeometry((64, 64); spacing=(0.5, 0.5))
seg = Segmentation(g)
seg = addsegment(seg, vessel_mask; name="vessel")
seg = addsegment(seg, hotspot_mask; name="hotspot")   # overlaps the vessel: a second layer
segment(seg, "hotspot")                              # a Bool image on g
```
"""
struct Segmentation{T<:Integer,N,I<:AbstractTomogram{T,N}} <: AbstractSegmentation{T,N}
  image::I
  segments::Vector{Segment}
  function Segmentation(image::I, segments::AbstractVector{<:Segment}) where {T<:Integer,N,I<:AbstractTomogram{T,N}}
    s = Vector{Segment}(segments)
    checksegments(image, s)
    new{T,N,I}(image, s)
  end
end

function Segmentation(labels::AbstractTomogram{<:Integer}, names::AbstractVector{<:AbstractString})
  isnothing(layerdim(namedaxes(labels))) ||
    throw(ArgumentError("labels with layers need the segments with their layers; give a vector of Segments"))
  lo, hi = isempty(labels) ? (0, 0) : extrema(parent(labels))
  (lo >= 0 && hi <= length(names)) ||
    throw(ArgumentError("the labels range from $lo to $hi; with $(length(names)) names they must lie in 0:$(length(names))"))
  Segmentation(labels, [Segment(n, 1, k) for (k, n) in enumerate(names)])
end

Segmentation(geometry::AbstractGeometry; eltype::Type{<:Integer}=UInt8) =
  Segmentation(Tomogram(zeros(eltype, size(geometry)), geometry), Segment[])

function checksegments(image::AbstractTomogram{T}, segments) where {T}
  D = namedaxes(image)
  count(a -> a isa LayerAxis, Tuple(D)) <= 1 ||
    throw(ArgumentError("a segmentation has at most one LayerAxis, got the dimensions $(keys(D))"))
  ld = layerdim(D)
  nlayers = isnothing(ld) ? 1 : size(image, ld)
  names = [s.name for s in segments]
  allunique(names) || throw(ArgumentError("segment names must be unique, got $names"))
  for s in segments
    1 <= s.layer <= nlayers ||
      throw(ArgumentError("segment $(repr(s.name)) lies in layer $(s.layer); the labels have $nlayers"))
    1 <= s.value <= typemax(T) ||
      throw(ArgumentError("segment $(repr(s.name)) has the value $(s.value); values lie in 1:$(typemax(T)) for $T labels"))
  end
  allunique((s.layer, s.value) for s in segments) ||
    throw(ArgumentError("two segments have the same layer and value"))
  nothing
end

# The array dimension marked by a LayerAxis, or nothing; from the type, so that it is a constant.
@generated function layerdim(::NamedTuple{names,DT}) where {names,DT}
  ld = findfirst(d -> fieldtype(DT, d) <: LayerAxis, 1:length(names))
  :($ld)
end

# The indices of layer l: l in the layer dimension, colons elsewhere.
@generated function layerindices(::NamedTuple{names,DT}, l::Int) where {names,DT}
  :(($((fieldtype(DT, d) <: LayerAxis ? :l : :(Colon()) for d in 1:length(names))...),))
end

Base.parent(seg::Segmentation) = parent(seg.image)
domain(seg::Segmentation) = domain(seg.image)
meta(seg::Segmentation) = meta(seg.image)

"""
    segments(seg)

The [`Segment`](@ref)s of the segmentation `seg`.
"""
segments(seg::Segmentation) = seg.segments

"""
    labels(seg)

The label maps of the segmentation `seg`, as the image it wraps.
"""
labels(seg::Segmentation) = seg.image

function findsegment(seg::AbstractSegmentation, name::AbstractString)
  s = segments(seg)
  k = findfirst(x -> x.name == name, s)
  k === nothing && throw(ArgumentError("no segment $(repr(name)); the segments are $(repr([x.name for x in s]))"))
  s[k]
end

"""
    segment(seg, name)

The segment `name` of the segmentation `seg` as a mask: an image of `Bool` on the grid and with the
non-grid dimensions of `seg` except the layers, `true` where the segment is. Computed by
comparison, on the device of the labels. Throws an `ArgumentError` if there is no such segment.
"""
function segment(seg::Segmentation, name::AbstractString)
  s = findsegment(seg, name)
  layer = isnothing(layerdim(namedaxes(seg))) ? seg.image : seg.image[layerindices(namedaxes(seg), s.layer)...]
  # into an array like the labels (on the CPU an Array{Bool}, not a BitArray, which resample fills in one thread)
  data = parent(layer)
  mask = similar(data, Bool)
  mask .= data .== s.value
  Tomogram(mask, domain(layer); meta=meta(layer))
end

Base.size(seg::Segmentation) = size(seg.image)
Base.IndexStyle(::Type{<:Segmentation{T,N,I}}) where {T,N,I} = IndexStyle(I)
Base.@propagate_inbounds Base.getindex(seg::Segmentation{T,N}, I::Vararg{Int,N}) where {T,N} = seg.image[I...]
Base.@propagate_inbounds Base.getindex(seg::Segmentation, i::Int) = seg.image[i]

Base.getindex(seg::Segmentation{T,N}, I::Vararg{SliceIndex,N}) where {T,N} = selectsegments(getindex, seg, I)
Base.view(seg::Segmentation{T,N}, I::Vararg{SliceIndex,N}) where {T,N} = selectsegments(view, seg, I)

function Base.getindex(seg::Segmentation; kwargs...)
  isempty(kwargs) && return seg
  seg[named_indices(seg, kwargs)...]
end

# A selection of the labels keeps the segments of the selected layers, renumbered.
function selectsegments(f, seg::Segmentation, I::Tuple)
  img = f(seg.image, I...)
  img isa AbstractTomogram || return img
  ld = layerdim(namedaxes(seg))
  isnothing(ld) && return Segmentation(img, seg.segments)
  Segmentation(img, layersegments(seg.segments, I[ld], size(seg, ld)))
end

layersegments(s, ::Colon, n) = s
layersegments(s, l::Integer, n) = [Segment(x.name, 1, x.value, x.meta) for x in s if x.layer == l]
layersegments(s, r::AbstractRange{<:Integer}, n) =
  [Segment(x.name, findfirst(==(x.layer), r), x.value, x.meta) for x in s if x.layer in r]

# other labels with the description of seg (meta under another name: addsegment has a keyword meta)
metaof(seg) = meta(seg)
relabel(seg, data) = Tomogram(data, domain(seg); meta=metaof(seg))

function Base.reverse(seg::Segmentation; dims=:)
  ds = dims isa Colon ? (1:ndims(seg)) : dims
  seg[ntuple(d -> d in ds ? (size(seg, d):-1:1) : Colon(), ndims(seg))...]
end

# Broadcasting gives plain images: the computation runs on the labels.
Base.BroadcastStyle(::Type{<:Segmentation}) = TomoStyle()
firstimage(seg::Segmentation, rest) = seg.image
unwrap(seg::Segmentation) = parent(seg)

Base.permutedims(seg::Segmentation, perm) = Segmentation(permutedims(seg.image, perm), seg.segments)
Base.copy(seg::Segmentation) = Segmentation(copy(seg.image), seg.segments)
# dropping dimensions and rotations keep the segments; the layers stay, an integer on the layer
# dimension keeps the segments of that layer
function Base.dropdims(seg::Segmentation; dims)
  ds = dims isa Integer ? (Int(dims),) : Tuple(Int.(dims))
  all(d -> size(seg, d) == 1, ds) || throw(ArgumentError("dropped dims must all be size 1"))
  seg[ntuple(d -> d in ds ? 1 : Colon(), ndims(seg))...]
end
Base.rotl90(seg::Segmentation{T,2}) where {T} = reverse(permutedims(seg, (2, 1)); dims=1)
Base.rotr90(seg::Segmentation{T,2}) where {T} = reverse(permutedims(seg, (2, 1)); dims=2)
Base.rot180(seg::Segmentation{T,2}) where {T} = reverse(seg)

# map works on the labels and gives a plain image, as broadcasting does
Base.map(f, seg::Segmentation, rest::AbstractArray...) = map(f, seg.image, rest...)
Base.map(f, seg::Segmentation, a::StaticArray, rest::AbstractArray...) = map(f, seg.image, a, rest...)

# an uninitialized array has no segments: similar gives images and arrays like those of the labels
Base.similar(seg::Segmentation, ::Type{S}) where {S} = similar(seg.image, S)
Base.similar(seg::Segmentation, ::Type{S}, dims::Dims) where {S} = similar(seg.image, S, dims)
Adapt.adapt_structure(to, seg::Segmentation) = Segmentation(adapt(to, seg.image), seg.segments)

function Base.summary(io::IO, seg::Segmentation)
  n = length(seg.segments)
  print(io, Base.dims2string(size(seg)), " Segmentation{", eltype(seg), "} with ", n, n == 1 ? " segment" : " segments",
        " in ", spacename(space(seg)), " with dims ", join(dims(seg), ", "))
end

"""
    addsegment(seg, mask; name, meta=NamedTuple())

The segmentation `seg` with the segment `name`: the voxels where `mask` is `true`. The labels are
copied; `seg` stays as it was.

* The segment goes into the first layer where no voxel of the mask has a nonzero label and the
  largest label is below `typemax` of the label type. Its value is that largest label plus 1; values
  freed by [`removesegment`](@ref) below it are not reused.
* If no layer fits, a layer is added with the value 1. Without a layer dimension, it is added at
  the end as a [`LayerAxis`](@ref) named `layer`.
* `mask`: an array of `Bool` with the size of `seg` without its layer dimension. A mask that is an
  image must be in the space and on the grid of `seg`. An empty mask still gets a value.
* `meta`: stored in the new [`Segment`](@ref).

Throws an `ArgumentError` if the name exists, if a mask image lies in another space or on another
grid, or if a new layer is needed and `seg` has a dimension named `layer` that is not a
`LayerAxis`. Throws a `DimensionMismatch` if the mask has the wrong size.
"""
function addsegment(seg::Segmentation{T}, mask::AbstractArray{Bool}; name::AbstractString,
                    meta=NamedTuple()) where {T}
  any(s -> s.name == name, seg.segments) && throw(ArgumentError("a segment $(repr(name)) exists already"))
  checkmask(seg, mask)
  m = mask isa AbstractTomogram ? parent(mask) : mask
  data = copy(parent(seg))
  ld = layerdim(namedaxes(seg))
  nlayers = isnothing(ld) ? 1 : size(seg, ld)
  for l in 1:nlayers
    layer = isnothing(ld) ? data : selectdim(data, ld, l)
    used = maximum(layer; init=zero(T))
    used < typemax(T) && !any((layer .!= 0) .& m) || continue
    v = Int(used) + 1
    layer .= ifelse.(m, T(v), layer)
    return Segmentation(relabel(seg, data), [seg.segments; Segment(String(name), l, v, meta)])
  end
  # a new layer, with the value 1
  if isnothing(ld)
    :layer in dims(seg) &&
      throw(ArgumentError("a new layer needs a dimension named layer, which the segmentation uses for another axis"))
    newdata = similar(data, (size(data)..., 2))
    selectdim(newdata, ndims(data) + 1, 1) .= data
    selectdim(newdata, ndims(data) + 1, 2) .= T.(m)
    image = Tomogram(newdata, geometry(seg); axes=merge(namedaxes(seg), (layer=LayerAxis(2),)), meta=metaof(seg))
  else
    newdata = cat(data, reshape(T.(m), ntuple(d -> d == ld ? 1 : size(data, d), ndims(data))); dims=ld)
    D = namedaxes(seg)
    newdims = NamedTuple{keys(D)}(ntuple(d -> d == ld ? LayerAxis(nlayers + 1) : D[d], length(D)))
    image = Tomogram(newdata, geometry(seg); axes=newdims, meta=metaof(seg))
  end
  Segmentation(image, [seg.segments; Segment(String(name), nlayers + 1, 1, meta)])
end

function checkmask(seg, mask)
  ld = layerdim(namedaxes(seg))
  want = isnothing(ld) ? size(seg) : Tuple(size(seg, d) for d in 1:ndims(seg) if d != ld)
  size(mask) == want ||
    throw(DimensionMismatch("the mask has size $(size(mask)); the segmentation without its layers $want"))
  if mask isa AbstractTomogram
    checkspaces(space(seg), space(mask), "a mask needs the space of the segmentation")
    isapprox(geometry(seg), geometry(mask)) ||
      throw(ArgumentError("the mask lies on another grid than the segmentation; resample it onto its grid"))
  end
  nothing
end

"""
    removesegment(seg, name)

The segmentation `seg` without the segment `name`: its voxels get the label 0, the other segments and
the layers stay. The labels are copied; `seg` stays as it was. Throws an `ArgumentError` if there is
no such segment.
"""
function removesegment(seg::Segmentation{T}, name::AbstractString) where {T}
  s = findsegment(seg, name)
  data = copy(parent(seg))
  ld = layerdim(namedaxes(seg))
  layer = isnothing(ld) ? data : selectdim(data, ld, s.layer)
  layer .= ifelse.(layer .== s.value, zero(T), layer)
  Segmentation(relabel(seg, data), filter(x -> x.name != name, seg.segments))
end

# Labels are not interpolated: nearest neighbor, and the segments stay.
supports(::LinearResampler, ::AbstractSegmentation) = false
supports(::BSplineResampler, ::AbstractSegmentation) = false

# a method for varying transforms too: with the untyped `t` below, the method of AbstractTomogram for
# varying transforms would be ambiguous
resample(r::AbstractResampler, seg::Segmentation, target::GridGeometry, t::AbstractVaryingTransform; kwargs...) =
  resample_segments(r, seg, target, t; kwargs...)
resample(r::AbstractResampler, seg::Segmentation, target::GridGeometry, t=nothing; kwargs...) =
  resample_segments(r, seg, target, t; kwargs...)

function resample_segments(r, seg, target, t; kwargs...)
  supports(r, seg) || throw(ArgumentError("$(nameof(typeof(r))) does not support $(summary(seg)); " *
                                          "labels are resampled with NearestResampler"))
  T = resample_eltype(r, eltype(seg))
  T <: Integer || throw(ArgumentError("$(nameof(typeof(r))) gives values of type $T; a segmentation needs a " *
                                      "resampler that keeps integer labels, such as NearestResampler"))
  Segmentation(resample(r, seg.image, target, t; kwargs...), seg.segments)
end
