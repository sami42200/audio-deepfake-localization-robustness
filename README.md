# Audio deepfake localisation robustness

Research code for Soumyadeep Roy's paired robustness study of temporal audio deepfake localisation. The core experiment uses identical 60-second AMI meeting excerpts under clean and 20 dB Gaussian-noise conditions. Each speaker group contributes three matched arms: untouched speech, a genuine-speech replacement (sham), and an F5-TTS replacement. The study uses seven calibration groups and 20 locked test groups.

## Main AMI result

| DF-Arena at fixed high threshold 0.80 | Clean | 20 dB Gaussian noise |
|---|---:|---:|
| Known-site AUC, fake versus genuine edit | 1.0000 | 0.9900 |
| Blind event F1 on fake-bearing minutes, IoU ≥ 0.5 | 0.8293 | 0.3333 |
| Blind event F1 across all three arms | 0.6939 | 0.1944 |
| Known edit site ranked strictly first among within-minute windows | 19/20 | 15/20 |
| Untouched / sham temporal false-alarm rate, each | 1.17% | 4.33% |

The known-site AUC uses the reference edit interval. Blind event F1 decodes the full minute without those coordinates. On the seven calibration groups the clean false-time budget was 4.2857%, yielding high thresholds of 0.84 for clean scores and 0.93 for noisy scores. Under noise the 0.93 threshold brought both control false-time rates down to 0.92% and produced 0.2963 fake-bearing event F1. These aggregate results come from the saved Kaggle notebook. See [provenance and experiment coverage](docs/reproduction.md).

## Recompute the main tables from saved scores

Use Python 3.11 or newer. The core replay runs on CPU and takes three checkpoint directories documented in the [input guide](docs/data.md).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m robustness.evaluate \
  --runtime /path/to/dataset/tdlmc_runtime \
  --delta /path/to/tdlmc-robustness-scores-v1 \
  --noisy-calibration /path/to/tdlmc_noise_calibration_v1 \
  --output outputs/ami-paired
```

The command writes calibration trials, frozen thresholds, locked-test metrics, group-level counts, ranking results, and confidence intervals. It checks the reference baseline and calibration values before writing. The saved score bundles are required for a numerical replay. The tests use synthetic scores and run independently of Kaggle.

```bash
python -m unittest discover -s tests -v
```

## Repository layout

| Path | Contents |
|---|---|
| [robustness/](robustness/) | Checkpoint reader, original locked AMI decoder, CPU evaluation |
| [docs/data.md](docs/data.md) | Checkpoint paths, schemas, and dataset sources |
| [docs/reproduction.md](docs/reproduction.md) | Metric definitions, notebook cell map, and coverage |
| [notebooks/kaggle-research-log.ipynb](notebooks/kaggle-research-log.ipynb) | Research history with original cell order and cleared outputs |
| [tests/](tests/) | Synthetic checks on decoding, ranking, and input validation |

The foundational TDLMC method is described in the [TDLMC preprint](https://arxiv.org/abs/2609.10051). The code is under the [MIT License](LICENSE). Obtain corpora, audio, and model checkpoints from their respective providers.
