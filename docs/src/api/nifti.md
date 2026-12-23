# NIfTI Files

With [NIfTI.jl](https://github.com/JuliaNeuroscience/NIfTI.jl) loaded, `Tomogram(niread(path))`
reads an image from a NIfTI file and `niwrite(path, img)` writes one. [Conventions of Formats and
Packages](@ref) shows how the affine matrix of NIfTI translates into a grid geometry.

## Reading

This file holds a T1-weighted MRI scan of a head, from the public domain dataset
[ds000001](https://doi.org/10.18112/openneuro.ds000001.v1.0.0) of OpenNeuro
([Schonberg et al. 2012](https://doi.org/10.3389/fnins.2012.00080)):

```@example nifti
using Tomograms, NIfTI, Downloads

url = "https://s3.amazonaws.com/openneuro.org/ds000001/sub-01/anat/sub-01_T1w.nii.gz"
img = Tomogram(niread(Downloads.download(url)))
summary(img)
```

```@example nifti
g = geometry(img)
```

The grid lies in [`RAS`](@ref), the patient space of NIfTI: `+x` points to the patient's right, `+y`
to the front and `+z` to the head. This file does not name its dimensions, so they are `x1`, `x2` and
`x3`. In this file they run along `x`, `y` and `z`, so the direction is `axis-aligned` and `img[x3=k]`
is an axial slice. In other files they may run in another order or be tilted; the columns of the
direction then say where `x1`, `x2` and `x3` point.

These are the slices nearest to the position `(0, 0, 0)`, with the patient's right on the right; the
face is blank in the file, as usual in public data:

```@example nifti
i, j, k = round.(Int, world_to_index(g, (0, 0, 0)))
axial, coronal, sagittal = img[x3=k], img[x2=j], img[x1=i]
using CairoMakie # hide
include(joinpath(pkgdir(Tomograms), "docs", "utils", "figures.jl")) # hide
fig = Figure(size=(1050, 400)) # hide
for (p, (title, s, coords, xlabel, ylabel)) in enumerate((("axial", axial, (1, 2), "x (mm)", "y (mm)"), # hide
    ("coronal", coronal, (1, 3), "x (mm)", "z (mm)"), ("sagittal", sagittal, (2, 3), "y (mm)", "z (mm)"))) # hide
  world_image!(world_axis(fig, (1, p); title, xlabel, ylabel), s; coords, colorrange=(0, 700)) # hide
end # hide
save("nifti_slices.png", fig) # hide
nothing # hide
```

![Axial, coronal and sagittal slices of the head, in millimeters](nifti_slices.png)

```@docs
Tomogram(::NIfTI.NIVolume)
```

## Writing

Every program reads the values of a file and its header, which keeps the positions of a grid in
[`LPS`](@ref) or RAS (written in RAS) and the times of a dimension `time`. The rest goes into a
header extension, which other programs skip: a description of the image in TOML, from which
`Tomogram(niread(path))` gives back the image as it was, with the names and axes of its dimensions,
the grid with its space, `Bool` values and the segments of a [`Segmentation`](@ref). The metadata
of the image is not written; `meta` adds a dictionary of your own. A file has its lengths in
millimeters; give the unit of a grid in other units, as in `niwrite(path, img; unit="m")` for the
meters of MPI. An example in LPS:

```@example nifti
g = GridGeometry((64, 64, 32); spacing=(0.5, 0.5, 1.0), center=(0, 0, 0), space=LPS())
img = Tomogram(rand(Float32, 64, 64, 32, 3), g;
               axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3),
                     echo=NumericAxis([2.1, 4.6, 7.1]; unit="ms")))
path = joinpath(mktempdir(), "image.nii.gz")
niwrite(path, img; meta=Dict("subject" => "07"))

back = Tomogram(niread(path))
# the same values, echo times and grid, and the dictionary
summary(back), parent(back) == parent(img), axis(back, :echo) == axis(img, :echo), geometry(back) == g, meta(back)
```

This is the description in the file; other programs see the header alone, with the grid in RAS and
the echoes as dimension 4, without their times:

```@example nifti
print(rstrip(String(copy(niread(path).extensions[1].edata)), '\0'))
```

The description counts only while the file has the values, positions and times that `niwrite`
wrote. A program that changes the file may keep the extension, as nibabel does; `Tomogram` then
warns and reads the header alone. Of spaces, Tomograms knows LPS, RAS and [`DefaultSpace`](@ref)
by name; a grid in another space comes back in DefaultSpace, with a warning.

`niwrite` needs a grid of three dimensions: select a single slice with a range, `img[z=16:16]`
instead of `img[z=16]`, and it keeps its position and thickness.

NIfTI has codes only for patient and template coordinates, so of a grid in another space, such as
DefaultSpace or the space of a scanner, the header keeps only the voxel widths, and other programs
differ in how they orient the image. For them to place it too, give the grid `space=LPS()` or
`space=RAS()` if its coordinates are the patient's, or map it there with a transform from its space
(see [Define a Space](@ref)).

Other dimensions, such as echoes or contrasts, follow the grid and `time` in the same file; those of
size 1 are left out of the header. FSLeyes, ITK-SNAP and MRIcroGL show files of all dimensions, but not every
program reads every file:

- AFNI reads at most 4 dimensions, SimpleITK at most 5. `split=:contrast` writes one file per
  contrast.
- 3D Slicer 5.12 and `antsRegistration -d 3` load only the first volume of a file with more than 3
  dimensions, without its orientation. `split=(:contrast, :time)` writes one file per volume.
- Of complex values, as MRI reconstructions have, MRIcroGL shows the real part, and programs built
  on ITK, such as `antsRegistration`, may read the product of real and imaginary part. Write the
  magnitude, `abs.(img)`.

Each file of a split holds its part of the image, and all of them give back the whole:

```@example nifti
paths = niwrite(joinpath(mktempdir(), "image.nii.gz"), img; split=:echo)
part = Tomogram(niread(paths[2]))
basename.(paths), summary(part), axis(part, :echo), parent(Tomogram(niread.(paths))) == parent(img)
```

```@docs
NIfTI.niwrite(::AbstractString, ::AbstractTomogram)
NIfTI.NIVolume(::AbstractTomogram)
Tomogram(::AbstractVector{<:NIfTI.NIVolume})
```
