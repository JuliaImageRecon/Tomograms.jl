# NIfTI Files

With [NIfTI.jl](https://github.com/JuliaNeuroscience/NIfTI.jl) loaded, a package extension writes
images to NIfTI files and reads them back. A file keeps the values, a grid in LPS or RAS (written in
RAS) and an evenly spaced axis `time`; of a grid in another space, it keeps only the spacing.
[Conventions of Formats and Packages](@ref) shows how the affine matrix of NIfTI translates into a
grid geometry.

```@example nifti
using Tomograms, NIfTI

g = GridGeometry((64, 64, 32); spacing=(0.5, 0.5, 1.0), center=(0, 0, 0), space=LPS())
img = Tomogram(rand(Float32, 64, 64, 32, 3), g;
               dims=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), time=NumericAxis(0:2; unit="s")))
path = joinpath(mktempdir(), "image.nii.gz")
niwrite(path, img)

back = Tomogram(niread(path))
summary(back), Tomograms.dims(back).time == 0:2,
isapprox(geometry(back), transform_geometry(g, transform_between(LPS(), RAS())))
```

Other dimensions, such as contrasts, follow the grid and `time` in the same file, so a time series
of several contrasts has 5 dimensions. Not every viewer reads such a file (AFNI refuses it); for one
file per contrast, call `niwrite` with `img[contrast=k]` for each `k`.

```@docs
NIfTI.NIVolume(::AbstractTomogram)
NIfTI.niwrite(::AbstractString, ::AbstractTomogram)
Tomogram(::NIfTI.NIVolume)
```
