# Nearest-neighbor and multilinear resampling: on the CPU in a loop on Julia's threads, on GPUs in a
# KernelAbstractions kernel (ext/TomogramsKernelAbstractionsExt.jl). The grid dimensions are given by
# `sd` (their positions in the data) and `pos` (for every dimension of the data its index among the
# grid ones, 0 for the others), both as type parameters, so that index tuples are built at compile time.

@inline grid_index(I::NTuple, ::Val{SD}) where {SD} = ntuple(k -> I[SD[k]], Val(length(SD)))

@inline with_grid(I::NTuple{N,Int}, ::Val{POS}, s) where {N,POS} = ntuple(d -> POS[d] == 0 ? I[d] : s[POS[d]], Val(N))

# inside the extent of the input voxels: up to half a voxel beyond the outermost centers
@inline inside(p::SVector{Ns,T}, n::NTuple{Ns,Int}) where {Ns,T} =
  all(ntuple(k -> T(0.5) <= p[k] <= n[k] + T(0.5), Val(Ns)))

# The input voxels read at a position `p` inside the input: the nearest one, or the 2^Ns corners
# around `p` with their weights
@inline voxels(::NearestResampler, n::NTuple{Ns,Int}, p) where {Ns} =
  ntuple(k -> clamp(unsafe_trunc(Int, round(p[k])), 1, n[k]), Val(Ns))
@inline function voxels(::LinearResampler, n::NTuple{Ns,Int}, p::SVector{Ns,T}) where {Ns,T}
  f = ntuple(k -> floor(p[k]), Val(Ns))
  # in the outer half voxel the neighbor beyond the edge is clamped to the edge voxel
  i0 = ntuple(k -> clamp(unsafe_trunc(Int, f[k]), 1, n[k]), Val(Ns))
  i1 = ntuple(k -> clamp(unsafe_trunc(Int, f[k]) + 1, 1, n[k]), Val(Ns))
  w = ntuple(k -> p[k] - f[k], Val(Ns))
  ntuple(Val(1 << Ns)) do c1
    c = c1 - 1
    idx = ntuple(k -> ((c >> (k - 1)) & 1) == 1 ? i1[k] : i0[k], Val(Ns))
    wc = prod(ntuple(k -> ((c >> (k - 1)) & 1) == 1 ? w[k] : one(T) - w[k], Val(Ns)))
    (idx, wc)
  end
end

# The value of those voxels at the indices `I` of the other dimensions
@inline combine(::NearestResampler, data, I, pos, idx, _) = @inbounds data[with_grid(I, pos, idx)...]
@inline function combine(::LinearResampler, data, I, pos, cs::NTuple{M,Any}, ::V) where {M,V}
  # ntuple, since map is not type-stable for the 32 or more corners of grids with 5 or more dimensions,
  # and @inline, else CUDA kernels call the closure for complex data and keep the corners in local memory
  terms = ntuple(Val(M)) do k
    @inline
    idx, wc = cs[k]
    wc * @inbounds(data[with_grid(I, pos, idx)...])
  end
  foldl(+, terms; init=zero(V))
end

@inline sample(r, data, I, pos, n, p, fillvalue) =
  inside(p, n) ? combine(r, data, I, pos, voxels(r, n, p), fillvalue) : fillvalue

function resample!(r::Union{NearestResampler,LinearResampler}, out::AbstractArray, img::AbstractTomogram,
                   imap::IndexMap; fillvalue=zero(eltype(out)))
  data = parent(img)
  sd = griddims(img)
  pos = ntuple(d -> something(findfirst(==(d), sd), 0), ndims(data))
  n = map(d -> size(data, d), sd)
  sample!(storage(out), out, data, imap, r, Val(pos), n, convert(eltype(out), fillvalue), Val(sd))
end

# The array that holds the elements of `a`, behind views and other wrappers. For GPU arrays, the
# extension for KernelAbstractions adds a method of `sample!`.
storage(a::AbstractArray) = (p = parent(a)) isa typeof(a) ? a : storage(p)

# On the CPU. Threads can write different elements of a strided array at once, but not of a BitArray,
# which packs 64 elements into a word. Arrays that are not strided are filled in one thread, as is a
# grid of 0 index dimensions (as from `g[1, 1, 1]`), which has no first grid dimension to split at.
function sample!(::AbstractArray, out, data, imap, r, pos, n, fillvalue, sd)
  if isempty(n) || !(out isa StridedArray)
    map!(I -> sample(r, data, Tuple(I), pos, n, imap(grid_index(Tuple(I), sd)), fillvalue), out, CartesianIndices(out))
  else
    threaded_sample!(out, data, imap, r, pos, n, fillvalue, sd, firstgrid(sd))
  end
end
firstgrid(::Val{SD}) where {SD} = Val(minimum(SD))

# Threads take the indices after the first grid dimension `m`. With several contrasts, coils or echoes
# before `m`, the voxels of a position are found once for all of them; with one index before `m` (or
# none), there is nothing to share, and each element is sampled directly.
function threaded_sample!(out::AbstractArray{<:Any,N}, data, imap, r, pos, n, fillvalue, sd, ::Val{m}) where {N,m}
  lead = CartesianIndices(ntuple(d -> axes(out, d), Val(m - 1)))
  outer = CartesianIndices(ntuple(d -> axes(out, m + d), Val(N - m)))
  i1 = ntuple(_ -> 1, Val(m - 1))
  if length(lead) == 1
    Threads.@threads for J in outer
      for x in axes(out, m)
        I = (i1..., x, Tuple(J)...)
        @inbounds out[I...] = sample(r, data, I, pos, n, imap(grid_index(I, sd)), fillvalue)
      end
    end
  else
    Threads.@threads for J in outer
      for x in axes(out, m)
        p = imap(grid_index((i1..., x, Tuple(J)...), sd))
        vs = inside(p, n) ? voxels(r, n, p) : nothing
        for L in lead
          I = (Tuple(L)..., x, Tuple(J)...)
          @inbounds out[I...] = isnothing(vs) ? fillvalue : combine(r, data, I, pos, vs, fillvalue)
        end
      end
    end
  end
  out
end
