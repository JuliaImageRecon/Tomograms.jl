@testitem "Aqua" tags = [:aqua] begin
  using Aqua
  # the NIfTI extension uses TOML, which dependencies of the package load, and CRC32c, which the package does not load
  Aqua.test_all(Tomograms; stale_deps=(ignore=[:CRC32c],))
end
