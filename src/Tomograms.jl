"""
    Tomograms

Images that know where their voxels are. A grid geometry places the voxels in a named coordinate
space. An image adds named dimensions to an array on such a grid. Transforms map positions between
spaces, and resampling puts an image onto another grid. Segmentations store named regions on a grid.
"""
module Tomograms

using LinearAlgebra, StaticArrays
using Compat: @compat
using Adapt
using KernelAbstractions
import Interpolations

const KA = KernelAbstractions

export AbstractSpace, DefaultSpace, LPS, RAS
export AbstractGeometry, GridGeometry, spacing, voxelsize, space, affine, index_to_world,
       world_to_index, fov, fov_center, axiscoords
export AbstractSpatialTransform, AffineTransform, AbstractVaryingTransform, TransformSeries, source, target, transform_between, transform_geometry
export GridAxis, NumericAxis, CategoricalAxis
export ImageDomain, dims, axis, dimnum
export AbstractTomogram, Tomogram, geometry, meta, withmeta, selectvalue
export AbstractResampler, NearestResampler, LinearResampler, BSplineResampler, resample
export AbstractSegmentation, Segmentation, Segment, LayerAxis, segments, segment, addsegment, removesegment

@compat public spacename, worlddims, origin, direction, subgrid, compose, checkspaces, support_mask, seriesdim
@compat public AbstractDomain, domain, griddims, unit, indexof, labels
@compat public resample!, default_resampler, supports, resample_eltype, IndexMap, index_map

include("spaces/spaces.jl")
include("geometry/geometry.jl")
include("transforms/transforms.jl")
include("images/images.jl")
include("resampling/resampling.jl")
include("segmentation/segmentation.jl")

"""
    support_mask(ig; space=DefaultSpace())

The support mask of an image grid of another package, as a [`Tomogram`](@ref) of `Bool` on its
grid geometry. With ImageGeoms.jl loaded, a method for an `ImageGeom` wraps `ig.mask` without
copying it.
"""
function support_mask end

end
