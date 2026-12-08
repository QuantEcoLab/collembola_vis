# Whole original centerline-component pilot

## Preserved version for later integration

The approved pilot is separately preserved as `centerline_component_v1` under
`outputs/integration_exp03_local/preserved_versions/centerline_component_v1/`.
It contains337 SHA-256-verified files: source snapshots, fixed configuration,
report, masks and section data, browser evidence, and a fresh7-test result.
See `README.md`, `version.json`, `unit_tests.txt`, and `SHA256SUMS.json` there.
This version has **not** been integrated into application measurement code.

This isolated read-only pilot uses the same20 organisms as the preceding branch
region pilot, from job `2f8ec2df4074`, image `AS_MOS_C1_3_008.jpg`.
It does not change application behavior, saved measurements, models, or earlier pilots.

## Selection and measurement

`final_body_mask` is exactly the whole8-connected original foreground component
intersected by the existing main centerline. Pink branches are not a condition.
Disconnected components are excluded; there is no largest/nearest fallback.
No unique intersected component, or multiple intersected components, produces
an explicit error instead of guessing. The line is rasterized only for component
lookup; the original floating-point line used for measurements stays unchanged.

No pixels outside the original mask are created. Original holes remain background.
There is no smoothing, interpolation, dilation, gap filling, or reskeletonization.
The previous main line, length, endpoints, section origins, normals, and integration
intervals are preserved. Only first-boundary ray widths change:

`V = Σ π × (w_i /2)² × Δl_i`

There are no separate branch cylinders. This is a mask-selection experiment on a
fixed line, not a new ground-truth assessment or an extension of that line.

## Files and reproduction

- `scripts/branch_region_pilot/component_geometry.py`: component selection.
- `scripts/branch_region_pilot/component_pilot.py`: guarded, non-overwriting runner.
- `scripts/branch_region_pilot/test_component_geometry.py`:7 synthetic tests,
  including a larger disconnected neighbor, background holes, branch-independent
  selection, and ambiguous/missing line intersections.
- `scripts/branch_region_pilot/component_gallery.html`: distinct original,
  previous-body, final-component, and cross-section layers.
- Output: `outputs/integration_exp03_local/centerline_component_pilot_v1/`.
- Local gallery: <http://127.0.0.1:8792/>.

Run the selector checks with:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=outputs/integration_exp03_local/runtime_dependencies:. \
  .venv-ruler-ft/bin/python -B -m unittest scripts.branch_region_pilot.test_component_geometry
```

The output contains frozen masks, JSON geometry, per-section CSVs, `REPORT.md`,
independent pixel/volume verification, source-input hashes/mtimes, browser
verification/screenshots, recipe snapshots, and an artifact hash seal. The runner
refuses to overwrite an existing output.

## Observed results

All20 originals already have one component. Their final masks therefore equal
the entire originals, both pixel-for-pixel and as PNG bytes. In these real cases
there are no disconnected source components to exclude; that behavior is covered
by synthetic tests rather than claimed as a real-sample observation.

Compared with the previous body masks,6,194 connected original pixels are
included,1,420 more than in the preceding pink-conditioned pilot. All20 mask
areas and volumes change, including the two previous branchless controls.
Volume changes range from +0.85% to +78.12% (median +24.62%). These are descriptive
changes in a stratified20-case pilot, not evidence of measurement accuracy.

Independent OpenCV labeling agrees with the SciPy producer for every final pixel.
All volumes were independently summed from every section. Browser verification
loaded all20 cases and checked layer switches, native zoom/shared pan, all-section
display, mask/CSV downloads, and absence of JavaScript errors or POST requests.
