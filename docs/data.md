# Data and checkpoint inputs

The CPU replay reads the following directories. Use the versions associated with the study run and record the Kaggle version IDs in any reproduction report. The notebook identifies the two Kaggle dataset handles. Version IDs and original files were unavailable during repository preparation.

| CLI input | Source | Required files under the supplied directory |
|---|---|---|
| `--runtime` | `tdlmc_runtime` inside [soumyadeep142/dataset](https://www.kaggle.com/datasets/soumyadeep142/dataset) | `experiment_design/locked_ami_split.json`, construction JSONs under `ami_f5_locked_v1/audio/`, and 81 clean DF-Arena arrays under `ami_f5_locked_v1/scores/df_arena/` |
| `--delta` | [soumyadeep142/tdlmc-robustness-scores-v1](https://www.kaggle.com/datasets/soumyadeep142/tdlmc-robustness-scores-v1) | `sha256_index.json` and 60 noisy locked-test DF-Arena arrays under `tdlmc_runtime/ami_f5_locked_v1/robustness_v1/scores/df_arena/noise_20db/` |
| `--noisy-calibration` | Saved Kaggle notebook output, `tdlmc_noise_calibration_v1` | `run_spec.json` and 21 noisy calibration arrays under `scores/df_arena/noise_20db/` |

In Kaggle, mount the two datasets and attach the saved calibration output. Pass the mounted paths shown in the notebook's Data panel. For a fresh GPU re-score of calibration recordings, cells 71–72 in the research log show how the study recovered the original run and scored the missing arrays. That path requires the original audio and scorer. The CPU replay uses metadata from the `audio/` directory and can run with JSON files alone in that directory.

The split JSON lists `calibration_components` and `locked_test_components` in run order. For each `<role>_<component>` the loader expects one `*_construction.json`. Its `site` object carries `component`, `role`, `insert_offset_s`, and `insert_duration_s`. Remove the suffix `_construction.json` to obtain the score filename prefix. Each prefix has a `_fake.npz`, `_real.npz`, and `_sham.npz` per condition. Each archive stores a finite `scores` vector of 59 fake probabilities, one per two-second window at a one-second hop. The delta index must declare `tdlmc_robustness_delta_v1` with `stress_score_count=240`. The replay checks the SHA-256 of each noisy test file it reads. The noisy calibration run spec must name DF-Arena `Speech-Arena-2025/DF_Arena_1B_V_1`, revision `fb6ce85de12c2c5a509d89114adaf827dd75f49f`, and the identical ordered calibration split.

## Upstream data

| Source | Role in the research log |
|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | Continuous meetings and timestamps for the main study |
| [ASVspoof 5](https://www.asvspoof.org/index2024.html) | Earlier constructed-conversation and attack-duration experiments |
| [CHiME-6](https://www.chimechallenge.org/challenges/chime6) | External matched-triplet sensitivity experiments |
| [VoxConverse](https://github.com/joonson/voxconverse) | External controls and synthetic-edit tests |
| [Basis Conversations 1500](https://huggingface.co/datasets/basis-ai/basis-conversations-1500) | Gated external false-alarm cohort |
| [DEMAND](https://zenodo.org/records/1227121) | Recorded-noise AMI extension |

The source notebook also includes detector checkpoint references and generator revisions where logged. Availability, usage terms, and redistribution permissions apply independently to each source.
