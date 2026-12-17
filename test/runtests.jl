# Test items (TestItemRunner): run all with `Pkg.test()`, a selection by tags with e.g.
# `Pkg.test(test_args=["geometry"])`, single items from VS Code. Items tagged :gpu run on JLArrays here and on
# a GPU with `julia test/gpu/run.jl <backend>`.
#
# Tags: :spaces, :geometry, :transforms, :domains, :images, :resampling, :segmentation, :operations, :extensions,
# :gpu, :aqua

using TestItemRunner

const TAGS = Symbol.(ARGS)

@run_package_tests filter = ti -> isempty(TAGS) || any(in(ti.tags), TAGS)
