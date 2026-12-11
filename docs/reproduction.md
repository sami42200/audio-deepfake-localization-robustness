# Reproduction guide

## Main protocol

1. Project each two-second window score onto its covered 10 Hz frames and average overlaps. Apply a 21-frame edge-padded median filter. Open an event when the score reaches the high threshold and close it when the score falls below `max(0, high − 0.20)`.
2. At high threshold 0.80, measure clean false time separately on untouched and sham controls in the seven calibration groups. Use the larger rate as the budget. Search thresholds 0.01 through 1.00 plus a no-alarm policy separately on the clean and noisy calibration scores. Maximize fake-bearing event F1 within the budget. Break ties by lower worst-control false time, proximity to 0.80, then higher threshold.
3. Freeze the policies before evaluating the 20 locked groups. Match at most one predicted interval to the one reference event per fake-bearing minute at IoU ≥ 0.5. Count the remaining predictions as false positives. The all-triplet F1 also counts events on untouched and sham controls as false positives. Temporal false-alarm rate is predicted positive time divided by total duration for each control arm.
4. Known-site AUC compares peak fake-arm scores with peak sham-arm scores across all group pairs, giving ties half credit. Candidate windows have centers within the reference insertion interval. The within-minute ranking statistic compares the highest fully contained fake-arm window with the highest fully disjoint window from the same recording.
5. Bootstrap paired differences by resampling whole speaker groups, using the same draws for each condition and policy. The CPU port uses 10,000 NumPy draws with seed 20261208. The original notebook uses CUDA's PyTorch random generator, so the CPU confidence interval endpoints can differ by Monte Carlo variation.

## Kaggle provenance

The linked notebook is an archived research log. Cell numbers are one-based and include Markdown cells. GPU scoring, extension pipelines, and recovery cells can depend on earlier saved artifacts and Kaggle kernel state. The CPU command covers the main paired AMI DF-Arena score analysis.

| Cells | Contents and evidence |
|---|---|
| 1–21 | Constructed ASVspoof 5 reviewer benchmark, stress tests, and early AMI controls |
| 22–48 | Environment setup, detector and AMI input verification, locked split, trial construction, and packaging |
| 49–67 | Robustness scoring and checkpoint construction, including clean and Gaussian score arrays |
| 68–76 | Within-meeting ranking, noisy calibration recovery, locked test calibration experiment, threshold sweep, score-trace diagnostic, and smoothing ablation. Use 69 for completed ranking, 73 for event metrics, and 76 for the smoothing study |
| 77–97 | AMI inventory audit and CHiME-6 pilot and expansion. Cell 97 reports nine of ten CHiME-6 groups scored |
| 98–111 | BAM baseline and successive recovery/calibration variants. Cells 99–100 contain incomplete recovery snippets in the source notebook. Cell 111 runs the 4 s versus 16 s comparison |
| 112–123 | Basis and VoxConverse external controls, synthetic stress tests, and checkpoint inventory |
| 124–128 | AMI noise and generator extensions. Cell 124 reports Gaussian and recorded noise on DF-Arena and XLSR. Cell 128 saves generator QC outputs and a blinded listener packet |

The README's event results come from cell 73, the known-site AUC from cell 124, and within-meeting ranking from cell 69. The notebook's original output is useful for provenance. To independently verify the final journal tables, retain the source checkpoint versions, saved run specs, and the exact report archives referenced in the manuscript.

The repository was tested with synthetic scores. Full Kaggle replay and correspondence between the journal's final table numbering and the archived extensions require the original checkpoint bundles and the final manuscript.
