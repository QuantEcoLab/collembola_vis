# Whole-original-component application integration

## Measurement rule

Application measurements now default to the approved Pilot20 rule
`whole_original_centerline_component_v1`:

1. Determine the single main line using the existing path-preparation algorithm.
2. Rasterize that line only for lookup in the original8-connected component labels.
3. Use the **entire unique intersected original component** as the final body mask.
4. Recompute external contours, area, perimeter and first-boundary perpendicular
   widths from that final mask, retaining the same floating-point main line and
   integration intervals.
5. Integrate `V = Σ π × (w_i /2)² × Δl_i` with the existing calibration and
   reliability/aggregate eligibility rules.

Pink/pruned branches remain diagnostic geometry. They do not select or remove
pixels from the final body. No mask interpolation, smoothing, dilation, background
filling, or bridging is used. Original holes stay background. Detached components
are excluded; missing/ambiguous line intersections produce an explicit invalid
measurement instead of a largest/nearest fallback.

`Config.whole_original_component=False` exists only for reference/regression
comparisons. The application always uses the default enabled configuration.

## Artifacts and viewer

New jobs save `body_masks/detNNNNN_body.png` separately from original segmentation
masks. Both viewer geometry and the new-job overview use the final component.
Historical jobs lacking final-body artifacts retain their original saved geometry
and overview behavior. The method's body-mask rule is recorded in result JSON,
contour JSON and Excel method metadata.

The table uses white backgrounds, standard dark text, very light gray hover, and
a thin neutral gray outline for the selected row. The five previously removed
columns remain excluded from both the table and Columns.

## Presentation IDs and exports

All stored measurement rows, masks, geometry references and database links retain
their original zero-based `detection_id`. Table cells and the selected-organism
heading/accessible label show `detection_id +1`. Sorting and selection still use
the original data/index.

`GET /api/contours/export/{job_id}?format=csv|excel` transforms only detection IDs
in memory for user downloads, including historical jobs. Excel Local widths
references use the same presentation IDs. Project ZIP measurement CSVs use the
same conversion. Saved CSV/Excel files are never rewritten by these downloads;
all non-ID values remain unchanged.

## Isolated preview, not a replacement

- Source: job `2f8ec2df4074`, `AS_MOS_C1_3_008.jpg`.
- New preview job: **`ccbodyv1a0002`**.
- New result directory:
  `outputs/integration_exp03_local/app_data/web_outputs/ccbodyv1a0002/`.
- Evidence/report directory:
  `outputs/integration_exp03_local/component_integration_v1/`.
- Local app: <http://127.0.0.1:9173/workspace>.
- Open visual example: **Detection ID234**, internal ID233.

Original segmentation masks were copied before recomputing. No segmentation or
detection inference ran, and no project/database measurement link was updated.
All5,094 protected preexisting result/model/annotation/calibration/database files
retained both their SHA-256 hashes and mtimes. The337-file separately preserved
approved Pilot20 version remains intact.

The new job has743 diagnostic rows, reflecting all nonempty masks already retained
in the source mask records. The historical export had738 rows; five preexisting
retained masks now also have diagnostic rows, without introducing detections.
There are742 finite candidate volumes;35 qualify for the current reliability-only
aggregate, totaling0.07057695553377447 mm³. The historical job used
`all_computed_volumes_v1` and totaled3.824690588905477 mm³ over738 rows. These two
totals therefore do not isolate the mask-rule effect. The aggregate policy was not
changed by this integration.

## Verification

- All20 reference masks, main lines and volumes match the approved Pilot20.
- Independent component labeling checks every new final mask against its original.
-0 final pixels outside original foreground; no unambiguous-line failures in this
  photo. Detached-fragment exclusion is covered by synthetic tests (the real masks
  in this particular preview are already single-component).
-742 finite volumes independently summed from all saved local sections.
- Actual browser CSV/Excel downloads checked: all743 IDs shifted by exactly1,
  all other CSV fields and58,935 Excel data rows unchanged.
-40 geometry/backend/export tests and33 frontend tests pass; production build passes.
- Browser checks sorting, selection, ID mapping, exact orange contour, white cell
  colors, gray selection/hover, Columns/All/Default and actual download buttons.

A first attempt was stopped by an overly restrictive temporary-file write guard
while creating Excel. Its partial new-only artifacts are retained under
`component_integration_v1/partial_first_run/`; it never became a completed job.
The completed second attempt constrained temporary files to its own new directory.
