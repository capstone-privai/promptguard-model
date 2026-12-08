# Span model: mmBERT-base on Trajectory-train-combined v6

The mmBERT-base BIO token classifier, retrained on the team's fourth training set, Trajectory-train-combined v6. It adds CredData weak-value trajectories and novel-file trajectories to the CredData, NoseyParker and infra-config trajectories of v1, all with label policy A. It uses the same recipe as [`configs/token-span-traj-combined-mmbert-base.yaml`](../../configs/token-span-traj-combined-mmbert-base.yaml); only the data differs, and it was trained from scratch. It is not a PromptGuard default (that is `models/span-detector-v10`), and it is not production-ready.

## Data and training

- **Data**: Trajectory-train-combined v6, split by [`scripts/prepare_traj_combined_v6.py`](../../scripts/prepare_traj_combined_v6.py) (fingerprint `bf417b46…`; see [TRAJ_COMBINED_V6.md](../../docs/ml_span/TRAJ_COMBINED_V6.md)).
  - CredData, NoseyParker and infra-config groups keep the v1 split; only their labels changed.
  - Train has 102,211 rows with 23,752 gold spans.
  - Validation has 13,270 rows with 3,027 gold spans: 1,202 CredData, 674 CredData weak values, 766 infra-config, 129 NoseyParker and 256 novel files.
  - The data holds values and is not in this repository.
- **Training**: [`configs/token-span-traj-combined-v6-mmbert-base.yaml`](../../configs/token-span-traj-combined-v6-mmbert-base.yaml).
  - Full fine-tune of [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) (307M parameters) at revision `c5955035`.
  - Windows of 512 tokens with stride 128; batch 4; learning rate 3e-5; seed 110; float16 autocast.
  - Trained on a Colab T4, about 2.9 hours per epoch including the validation pass. It ran all 4 epochs.
  - The Colab runtime was reclaimed several times. The run kept its training state on Drive and resumed each time from the last finished epoch, so only the unfinished epoch's progress was lost.
- **Selection**: epoch and cutoff chosen on validation only, by exact-span F2 at every observed span score with precision as the tie-break. Selected: epoch 3, cutoff 0.782.

## Validation results

Exact-span counts: a prediction counts only if its start and end match a gold span exactly. Test was not scored; the NoseyParker and infra-config tests are the team's hold-outs, and the CredData test groups stay closed.

| Validation set (gold spans) | Found / false / missed | Precision | Recall | F2 |
|---|---:|---:|---:|---:|
| **Combined (3,027)** | **2,700 / 521 / 327** | **0.838** | **0.892** | **0.881** |
| CredData-trajectory part (1,202) | 1,031 / 327 / 171 | 0.759 | 0.858 | 0.836 |
| CredData weak-value part (674) | 624 / 95 / 50 | 0.868 | 0.926 | 0.914 |
| infra-config part (766) | 691 / 81 / 75 | 0.895 | 0.902 | 0.901 |
| NoseyParker-trajectory part (129) | 116 / 11 / 13 | 0.913 | 0.899 | 0.902 |
| novel-files part (256) | 238 / 7 / 18 | 0.971 | 0.930 | 0.938 |

The per-source rows use the cutoff chosen on the combined set.

| Epoch | Cutoff | Found / false / missed | F2 |
|---:|---:|---:|---:|
| 1 | 0.642 | 2,555 / 424 / 472 | 0.847 |
| 2 | 0.637 | 2,680 / 609 / 347 | 0.870 |
| **3** | **0.782** | **2,700 / 521 / 327** | **0.881** |
| 4 | 0.574 | 2,481 / 421 / 546 | 0.826 |

- Epoch 4 lost recall (546 missed), mostly on CredData (331 missed) and NoseyParker (38), so epoch 3 was kept.
- Most false positives come from CredData (327 of 521).
- The v1 span model (`span-traj-combined-mmbert-base`, not in this repository) scored F2 0.868 on the v1 validation set. That set has fewer sources and v1 labels, so the two numbers are not directly comparable.

## Weights stored in float16

`model.safetensors` holds the trained float32 weights rounded to float16 by [`scripts/half_bundle.py`](../../scripts/half_bundle.py), which halves the file for Git LFS. `MLSpanDetector` still loads the model in float32.

Validation was rescored with `MLSpanDetector` on both copies. The float32 bundle and the float16 bundle gave the same counts, 2,700 / 522 / 327. That is one false positive more than the training evaluation (521), for both copies, so it is not the float16 rounding; most likely a span scoring right at the cutoff lands differently under the training evaluation's float16 autocast. The check is recorded in `span_bundle.json` under `half_storage`.

## Files

- `model.safetensors`: the fine-tuned BIO token classifier, float16 (Git LFS).
- `config.json`, `tokenizer.json` (Git LFS; the same file as `models/span-creddata-np-mmbert-base`), `tokenizer_config.json`, `special_tokens_map.json`: model and tokenizer files.
- `span_bundle.json` holds:
  - window length 512 and stride 128
  - the cutoff as `threshold`, and `best_epoch`
  - backbone and revision, and how the model was trained
  - `half_storage`

## Using it

```python
from privai_model.ml_span.runtime import MLSpanDetector
detector = MLSpanDetector('models/span-traj-combined-v6-mmbert-base')
findings = detector.scan_text(text)
```

Pull only this folder with `git lfs pull --include "models/span-traj-combined-v6-mmbert-base/*"`.

The base checkpoint is listed under the MIT license. Its license and notices apply to the upstream model.
