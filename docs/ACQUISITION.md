# Acquisition details

## Hardware

Captures use an IDS U3-3990SE-C-HQ color camera behind a linear polarizer on a
Thorlabs ELL14 rotation stage, stepped from 0° to 179° in 1° increments. Each
sweep uses 35 ms exposures, with exposure, gain and white balance fixed for
the whole sweep. The exact stage commands and the numeric gain were not
stored per capture, and the stage's accuracy is the manufacturer's
specification rather than a measurement of our rig.

The lens is an Edmund Optics 16 mm with a maximum aperture of f/1.8. The
working aperture, the polarizer's make, model and extinction ratio, and the
lighting setup were not recorded.

## Timing

Each of the 199 multi-pose raw captures has a `timing.csv` with 180 rows, one
per frame. Summing its `total_frame_s` column gives the host-side duration of
the frame loop. The per-capture sums are in `manifests/capture_timing.csv`,
and summary statistics are in `manifests/raw_inventory_summary.json`.

This time excludes initialization, homing, writing to disk, removing the
polarizer and taking the RGB image, so it is not the total time per scene.
For the multi-pose captures, the code sleeps about 150 ms after each stage
command. Neither that sleep nor the roughly 85 µs serial command confirms
that the stage has finished moving and settled.

The tabletop and outdoor captures have no timing logs, and the delay between
each sweep and its RGB image was not recorded. Exposure time alone
underestimates the length of a sweep.

## Angle synchronization

The capture code reads from a continuously running, buffered camera stream:
it commands the stage, sleeps, and then takes the next finished frame. The
saved records have no sensor timestamps, frame IDs, encoder readback or
motion-complete signal, so nothing confirms that each exposure started after
the stage settled. The copy of the capture code that we have was saved after
the acquisitions and may differ from the version that ran.

A constant buffer lag or angle offset would rotate the fitted `(S1, S2)` while
barely changing the agreement between sparse and dense fits of the same
stack. Those agreement tests therefore cannot verify the physical polarizer
angle. The angles in the release are the commanded angles in frame order,
not encoder readings.

## Calibration

The supplementary calibration experiment finds a global +128.55° offset
between our angle convention and that of the reference DoFP camera. The
released labels and weights use the original commanded-angle convention,
without this offset. A copy of the labels rotated by +128.55° was made during
the research. It is not released and does not match the released weights.

No dark-frame, flat-field or radiometric calibration was stored. For outdoor
scenes, fixed camera settings and a static scene do not guarantee that the
lighting stayed the same between the sweep and the RGB image.

## Angular-count analysis

For each angle budget N, the base index set is `floor(180*j/N)` for
`j=0..N-1`. Integer offsets modulo 180 are applied, and duplicate sets are
removed. This gives `180/gcd(180,N)` distinct phase sets: 45 for N=4, 8, 16
and 32, and 2 for N=90. Not all phase sets are mutually disjoint.

Each phase set is paired with a shifted set of the same size that shares no
frames with it. The pairing offsets are 22, 11, 6, 3 and 1 indices for
budgets 4, 8, 16, 32 and 90. The AoLP disagreement between the two disjoint
fits is about 18.54°, 14.19°, 10.59°, 7.63° and 4.41°, respectively.

DN (digital number) is the stored 8-bit intensity value. The held-out NRMSE in
Figure 5(c) measures **polarizer-filtered intensity**, not Stokes parameters,
DoLP or AoLP. For each pixel it is the RMSE over the left-out frames divided
by the dense mean intensity, averaged over valid pixels. The 179-view
leave-one-out result is a reference point from the same stack. N=180 has no
left-out frames.

## Full-resolution re-analysis

`tools/fit_polarization.py` fits color Stokes coefficients to one sweep and
exports them with per-channel residual RMSE and NRMSE and a green-channel
encoded map. It accumulates the fit incrementally, so it never holds the full
angular stack in memory. Single-channel raw frames need an explicit Bayer
pattern:

```bash
python tools/fit_polarization.py --raw-dir cleaned_0006/frames \
  --angles-csv cleaned_0006/angles.csv --bayer BG \
  --output outputs/cleaned_0006_fit
```

Here `cleaned_0006/` is one pair's folder from its sweep archive (see
`DATASET.md`). Outdoor captures have no angle logs and need
`--nominal-index-angles`; synthetic sweeps need `--grayscale`. The
tool writes to a new output directory and never overwrites the released
labels. Full-resolution residual maps for the whole dataset are not included.
