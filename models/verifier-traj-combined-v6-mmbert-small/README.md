# Back-end verifier: mmBERT-small on Trajectory-train-combined v6

The local back-end verifier retrained on the team's fourth training set, Trajectory-train-combined v6. It adds CredData weak-value trajectories and novel-file trajectories to the CredData, NoseyParker and infra-config trajectories of v1. For each **ambiguous** detector candidate it gives P(MASK); strong candidates are masked without it. Same recipe as [`models/verifier-traj-combined-mmbert-small`](../verifier-traj-combined-mmbert-small/README.md); only the data differs. It is not production-ready.

## Data and training

- **Data**: the detector's candidates on the span rows of [`scripts/prepare_traj_combined_v6.py`](../../scripts/prepare_traj_combined_v6.py) (see [TRAJ_COMBINED_V6.md](../../docs/ml_span/TRAJ_COMBINED_V6.md)).
  - Candidates were made by `scripts/colab_verifier.sh prepare v6` with the detector the earlier verifiers used: promptguard-claude-demoV0 `668c2c1`, CredSweeper 1.19.0, gitleaks 8.30.1.
  - All candidates: 28,761 in train and 4,036 in validation.
  - Ambiguous candidates, which the verifier sees: 11,154 in train (5,346 MASK) and 1,912 in validation (802 MASK). Dataset fingerprint `4db78d36…`.
  - The candidate data holds values and is not in this repository.
- **Training**: [`configs/verifier-traj-combined-v6-mmbert-small.yaml`](../../configs/verifier-traj-combined-v6-mmbert-small.yaml).
  - Full fine-tune of [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) at revision `abc32620`.
  - Window 256, batch 8, 3 epochs, seed 42, float32, on a Colab T4 (about 7 minutes per epoch).
- **Selection**: the epoch with the lowest validation loss, epoch 3.
  - Train loss by epoch: 0.233, 0.050, 0.032. Validation loss by epoch: 0.757, 0.805, 0.592.
  - Thresholds are the highest scores that reach the recall target on validation: 0.0529 at recall 0.99 (the deployment threshold) and 0.99995 at recall 0.95.

## Validation results

Test was not scored. The NoseyParker and infra-config tests are the team's hold-outs, and the CredData test groups stay closed.

System level, strong candidates plus this verifier at the deployment threshold. Candidates count when they overlap a gold span; these are not exact-span metrics.

| Validation set (gold spans) | Masked | False masks | Gold reached | Precision | Recall | F2 |
|---|---:|---:|---:|---:|---:|---:|
| **Combined (3,027)** | **3,015** | **674** | **2,341** | **0.777** | **0.773** | **0.774** |
| CredData-trajectory part (1,202) | 1,499 | 499 | 1,000 | 0.667 | 0.832 | 0.793 |
| CredData weak-value part (674) | 653 | 110 | 543 | 0.832 | 0.806 | 0.811 |
| infra-config part (766) | 541 | 16 | 525 | 0.970 | 0.685 | 0.728 |
| NoseyParker-trajectory part (129) | 115 | 8 | 107 | 0.930 | 0.830 | 0.848 |
| novel-files part (256) | 207 | 41 | 166 | 0.802 | 0.648 | 0.674 |
| (reference) combined, mask every candidate | 4,036 | 1,687 | 2,349 | 0.582 | 0.776 | 0.728 |
| (reference) combined, strong candidates only | 2,124 | 577 | 1,547 | 0.728 | 0.511 | 0.544 |

- **The verifier removes 1,013 of the 1,687 false masks** that masking every candidate would make, and loses 8 of the 2,349 gold spans the candidates reach.
- **On the sources v1 also had, it matches or beats the v1 verifier.** Those sources keep the v1 split, so the validation groups are the same. Their labels follow v6's label policy A, so the two runs are close to comparable but not exactly.
  - CredData-trajectory: 1,000 gold reached and 499 false masks (F2 0.793), against 989 and 525 (F2 0.785) for `verifier-traj-combined-mmbert-small`. Policy A gives this part 1,202 gold spans, against 1,196 in v1.
  - infra-config (F2 0.728 against 0.729) and NoseyParker (0.848, the same) are unchanged.
- **Recall on the new sources is capped by the detector.** The candidates reach 168 of the 256 novel-file gold spans (0.656) and 543 of the 674 weak-value ones (0.806). The verifier keeps 166 and 543 of them.

Candidate level at the deployment threshold: 891 of the 1,912 ambiguous validation candidates are masked, including 794 of the 802 MASK candidates (precision 0.891, recall 0.990).

## Weights stored in float16

`model.safetensors` holds the trained float32 weights rounded to float16 ([`scripts/half_bundle.py`](../../scripts/half_bundle.py)). That halves the file for Git LFS; the loader still computes in float32.

The ambiguous validation candidates were rescored with both copies, and the check is recorded in `bundle.json` under `half_storage`. Both copies mask the same 891 candidates and miss the same 8 MASK candidates; no decision changed (largest P(MASK) difference: 0.013).

## Files

- `model.safetensors`: the fine-tuned classifier, float16 (Git LFS).
- `config.json`, `tokenizer.json` (Git LFS; the same file as the other mmBERT-small bundles), `tokenizer_config.json`, `special_tokens_map.json`: model and tokenizer files.
- `bundle.json` holds:
  - model version, backbone and revision
  - selected epoch
  - thresholds per recall target, and the deployment target 0.99
  - dataset fingerprint
  - `half_storage`

## Using it

```python
from privai_model.verifier.runtime import CandidateVerifier
verifier = CandidateVerifier('models/verifier-traj-combined-v6-mmbert-small')  # threshold: recall 0.99 on validation
scores = verifier.score(text, source, candidates)  # mask an ambiguous candidate if score >= verifier.threshold
```

`privai_model.inference.predict.load_model` reads the bundle directly. Pull only this folder with `git lfs pull --include "models/verifier-traj-combined-v6-mmbert-small/*"`.

The base checkpoint is listed under the MIT license. Its license and notices apply to the upstream model.
