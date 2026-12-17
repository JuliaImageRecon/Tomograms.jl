# Setups shared by the test items.

# The array type of the device under test: JLArray (GPU arrays on the CPU) or, with test/gpu/run.jl,
# the backend chosen by TOMOGRAMS_TEST_DEVICE. `allowscalar` is the function of the backend that
# allows or forbids access to single elements.
@testsnippet Device begin
  using Adapt

  DeviceArray, allowscalar = let device = get(ENV, "TOMOGRAMS_TEST_DEVICE", "jlarrays")
    pkg, name = Dict("jlarrays" => ("JLArrays", :JLArray), "cuda" => ("CUDA", :CuArray),
                     "rocm" => ("AMDGPU", :ROCArray))[device]
    backend = Base.require(Base.identify_package(pkg))
    getproperty(backend, name), getproperty(backend, :allowscalar)
  end
end
