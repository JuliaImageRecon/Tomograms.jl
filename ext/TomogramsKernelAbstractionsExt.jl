# Nearest-neighbor and multilinear resampling into GPU arrays, also behind views and other wrappers,
# in one KernelAbstractions kernel: one work item per output element, sampled as on the CPU.
module TomogramsKernelAbstractionsExt

using Tomograms, KernelAbstractions
using GPUArraysCore: AbstractGPUArray
using Tomograms: sample, grid_index

@kernel inbounds = true function resample_kernel!(out, @Const(data), imap, r, pos, n, fillvalue, sd)
  I = @index(Global, Cartesian)
  It = Tuple(I)
  p = imap(grid_index(It, sd))
  out[I] = sample(r, data, It, pos, n, p, fillvalue)
end

function Tomograms.sample!(::AbstractGPUArray, out, data, imap, r, pos, n, fillvalue, sd)
  resample_kernel!(get_backend(out))(out, data, imap, r, pos, n, fillvalue, sd; ndrange=size(out))
  out
end

end
