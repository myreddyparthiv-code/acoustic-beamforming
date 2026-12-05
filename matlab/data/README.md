# Head model data

`head_model.mat` is the head the 3D simulation uses: a 1 mm grid that stores,
for every cube, how much of it is bone and how much lies in the brain cavity.
`matlab/build_head_model.m` makes it and explains each step.

It is derived from two surface meshes, `skull_outer.stl` and `skull_inner.stl`,
of the transcranial ultrasound benchmark:

- J.-F. Aubry et al., "Benchmark problems for transcranial ultrasound
  simulation: Intercomparison of compressional wave models", *J. Acoust. Soc.
  Am.* 152, 1003 (2022).
- Meshes: https://github.com/ucl-bug/transcranial-ultrasound-benchmarks
  (folder `intercomparison/skull-stl`), by Bradley Treeby, University College
  London, under the GNU Lesser General Public License v3
  (https://www.gnu.org/licenses/lgpl-3.0.html).

The meshes themselves are not stored here. `build_head_model.m` downloads them
(13 MB) into `skull-stl/` when it runs. What we changed: the origin was moved
to the middle of the brain cavity (mesh point 0, -17, 15 mm), the surfaces
were turned into 1 mm cubes, and the cavity below z = -85 mm (the spinal
canal) is not counted as brain.

Cite the paper above in the report when you use results from this model.
