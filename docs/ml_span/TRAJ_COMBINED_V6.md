# 네 번째 학습 데이터(Trajectory-train-combined v6)로 학습한 모델

팀이 준 네 번째 학습 데이터 `Trajectory-train-combined` v6으로 세 번째 데이터 때와 같은 두 모델을 다시 학습했습니다.

| 모델 | 설정 | 가중치 |
|---|---|---|
| span mmBERT-base | [`token-span-traj-combined-v6-mmbert-base.yaml`](../../configs/token-span-traj-combined-v6-mmbert-base.yaml) | [`models/span-traj-combined-v6-mmbert-base/`](../../models/span-traj-combined-v6-mmbert-base/README.md) |
| verifier mmBERT-small | [`verifier-traj-combined-v6-mmbert-small.yaml`](../../configs/verifier-traj-combined-v6-mmbert-small.yaml) | [`models/verifier-traj-combined-v6-mmbert-small/`](../../models/verifier-traj-combined-v6-mmbert-small/README.md) |

각 설정은 v1 때의 설정([TRAJ_COMBINED.md](TRAJ_COMBINED.md))에서 데이터, 저장 위치, 모델 버전만 바꾼 것입니다. 팀의 TRAINING.md가 요구한 대로, v6와 v1의 차이가 데이터에서만 오도록 warm start 없이 처음부터 학습했습니다.

**epoch과 cutoff는 validation에서만 고릅니다. test는 채점하지 않습니다.** NoseyParker와 infra-config의 test는 팀이 갖고 있는 hold-out이고, CredData test 그룹은 닫아 둡니다.

## 데이터

- **원본**: 팀이 준 `Trajectory-train-combined-v6`(Git에 없음). 안에 든 여섯 파일의 sha256은 [`scripts/prepare_traj_combined_v6.py`](../../scripts/prepare_traj_combined_v6.py)에 고정했습니다.
  - v1의 세 원본(CredData, NoseyParker, infra-config trajectory)을 라벨 정책 A로 다시 라벨링했습니다. 자격 증명 자리에 들어간 리터럴은 약한 값이어도 비밀값이고, 한 글자 값과 인증 방식 이름, `x-oauth-basic`은 비밀값이 아닙니다.
  - 새 원본 두 개가 더해졌습니다.
    - **CredData weak values**: CredData train 파일의 자격 증명 자리에 약한 값을 넣고 Claude Code로 돌린 trajectory입니다. 그룹 ID 구성은 CredData와 같습니다.
    - **novel files**: 다른 원본에 없는 파일 종류 25가지입니다. 파일 하나가 한 그룹입니다.
- **분할** (fingerprint `bf417b46…`):
  - CredData, NoseyParker, infra-config 그룹은 v1 분할(`13796746…`)을 그대로 따릅니다. 바뀐 것은 라벨뿐입니다. CredData test 그룹은 어느 모델도 학습하지 않은 hold-out으로 남습니다.
  - CredData weak-value 그룹은 같은 그룹 ID를 가진 CredData 그룹의 분할을 따릅니다(test 포함). 그래서 같은 원본 파일이 두 split에 나뉘지 않습니다. CredData에 없는 weak-value 그룹 1개는 train에 둡니다.
  - novel files는 v1의 infra-config처럼 나눕니다. 정답이 있는 행의 텍스트나 템플릿이 같은 그룹을 한 단위로 묶고, novel files 정답의 3%가 넘는 단위는 train에 두고, validation이 novel files 정답의 10%에 이를 때까지 seed 해시 순서로 채웁니다.
  - 원본을 가리지 않고 텍스트와 템플릿으로 행을 묶습니다. 서로 다른 고정 분할을 잇는 단위는 0개였습니다.

| split | 행 | 정답 span |
|---|---:|---:|
| train | 102,211 | 23,752 |
| validation | 13,270 | 3,027 |
| test (채점 안 함) | 7,077 | 1,854 |

validation 정답 3,027개의 출처: CredData 1,202, CredData weak values 674, infra-config 766, NoseyParker 129, novel files 256.

- **v1 모델과 바로 비교할 수 없습니다**: validation에 새 원본 두 개가 더해졌고, 라벨 정책 A 때문에 CredData validation 정답이 1,196개에서 1,202개가 됐습니다. infra-config(766)와 NoseyParker(129)의 정답 수는 v1과 같습니다.

## 학습 경과

Colab T4 한 대에서 `bash scripts/colab_v6_all.sh`로 span mmBERT-base, verifier 후보 준비, verifier mmBERT-small 순서로 돌렸습니다.

- **span mmBERT-base**: epoch마다 39,990 batch, T4에서 epoch당 약 2.9시간(validation 포함)이었습니다.
  - 런타임이 여러 번 회수됐지만, 학습 상태를 Drive에 저장해 두어 마지막으로 끝난 epoch부터 이어 갔습니다. 잃은 것은 끝나지 않은 epoch의 진행분뿐입니다.
  - Drive 15GB가 모자라서, 바꿔 쓰는 체크포인트를 휴지통을 거치지 않고 Drive API로 바로 지웁니다([`drive.py`](../../src/privai_model/token_span/drive.py)). 새 사본을 다 쓴 뒤에 옛 사본을 지워서, 저장 도중에 끊겨도 저장본이 남습니다.
  - epoch 중간에 1시간마다 저장하는 기능도 넣었지만, 학습 상태(3.7GB)를 두 벌 둘 자리가 없어서 이번 run에서는 건너뛰었습니다(`checkpoint_not_saved: no room`).
- **verifier**: 후보 준비에 약 30분(CPU), 학습에 epoch당 약 7분이 걸렸습니다.

## 결과: span mmBERT-base (validation)

exact-span 기준입니다. 예측의 시작과 끝이 정답과 정확히 같아야 맞은 것으로 셉니다. 선택: epoch 3, cutoff 0.782(validation F2 최대).

| epoch | cutoff | 찾음 / 오탐 / 놓침 | precision | recall | F2 |
|---:|---:|---|---:|---:|---:|
| 1 | 0.642 | 2,555 / 424 / 472 | 0.858 | 0.844 | 0.847 |
| 2 | 0.637 | 2,680 / 609 / 347 | 0.815 | 0.885 | 0.870 |
| **3** | **0.782** | **2,700 / 521 / 327** | **0.838** | **0.892** | **0.881** |
| 4 | 0.574 | 2,481 / 421 / 546 | 0.855 | 0.820 | 0.826 |

출처별(epoch 3, 합친 셋에서 고른 cutoff):

| 셋 (정답 수) | 찾음 / 오탐 / 놓침 | precision | recall | F2 |
|---|---|---:|---:|---:|
| CredData (1,202) | 1,031 / 327 / 171 | 0.759 | 0.858 | 0.836 |
| CredData weak values (674) | 624 / 95 / 50 | 0.868 | 0.926 | 0.914 |
| infra-config (766) | 691 / 81 / 75 | 0.895 | 0.902 | 0.901 |
| NoseyParker (129) | 116 / 11 / 13 | 0.913 | 0.899 | 0.902 |
| novel files (256) | 238 / 7 / 18 | 0.971 | 0.930 | 0.938 |

- **epoch 4에서 recall이 크게 떨어졌습니다**(놓침 327 → 546). 대부분 CredData(놓침 171 → 331)와 NoseyParker(13 → 38)에서 나왔습니다. 그래서 epoch 3을 골랐습니다.
- **가장 약한 곳은 CredData입니다.** 오탐 521개 중 327개가 CredData에서 나옵니다.
- **새 원본은 잘 잡습니다.** novel files는 오탐 7개, CredData weak values는 recall 0.926입니다.
- **float16 사본**: `MLSpanDetector`로 float32 원본과 float16 사본을 다시 채점하면 둘 다 2,700 / 522 / 327입니다. 학습 때 평가보다 오탐이 1개 많은데, 두 사본이 같으므로 float16 반올림 때문은 아닙니다. cutoff 바로 근처의 span 하나가 학습 때 평가(float16 autocast)와 다르게 떨어진 것으로 보입니다.

## 결과: verifier mmBERT-small (validation)

검증기는 ambiguous 후보만 다시 판정하고, 기준값은 배포 기본인 recall 0.99입니다. 지표는 후보 단위라서 exact-span으로 세는 span 모델의 F2와 직접 비교할 수 없습니다.

| 정책 (합친 validation, 정답 3,027) | 가린 후보 | 오탐 | 닿은 정답 | precision | recall | F2 |
|---|---:|---:|---:|---:|---:|---:|
| 전부 가림 (union) | 4,036 | 1,687 | 2,349 | 0.582 | 0.776 | 0.728 |
| strong만 가림 | 2,124 | 577 | 1,547 | 0.728 | 0.511 | 0.544 |
| **strong + mmBERT-small** | **3,015** | **674** | **2,341** | **0.777** | **0.773** | **0.774** |

출처별(strong + 검증기):

| 셋 (정답 수) | 가린 후보 | 오탐 | 닿은 정답 | precision | recall | F2 | v1 검증기 F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CredData (1,202) | 1,499 | 499 | 1,000 | 0.667 | 0.832 | 0.793 | 0.785 |
| CredData weak values (674) | 653 | 110 | 543 | 0.832 | 0.806 | 0.811 | – |
| infra-config (766) | 541 | 16 | 525 | 0.970 | 0.685 | 0.728 | 0.729 |
| NoseyParker (129) | 115 | 8 | 107 | 0.930 | 0.830 | 0.848 | 0.848 |
| novel files (256) | 207 | 41 | 166 | 0.802 | 0.648 | 0.674 | – |

- **검증기가 오탐 1,687개 중 1,013개를 없앱니다.** 후보가 닿는 정답 2,349개 중 놓치는 것은 8개입니다.
- **v1에도 있던 원본에서는 v1 검증기와 같거나 조금 낫습니다.** 같은 validation 그룹이지만 라벨 정책이 달라서 완전히 같은 비교는 아닙니다.
- **새 원본의 recall은 탐지기 후보가 막고 있습니다.** 후보가 novel files 정답의 66%(168/256), weak values 정답의 81%(543/674)에만 닿습니다. 나머지는 span 모델이 메워야 하는 부분입니다.
- **선택**: validation loss가 가장 낮은 epoch 3입니다(epoch별 0.757, 0.805, 0.592). recall 0.99 기준값은 0.0529입니다.
- **float16 사본**: float32 원본과 판정이 하나도 다르지 않습니다(가린 후보 891, 놓친 MASK 8).

## 남은 일: v1 span 모델과 같은 validation으로 비교

v1 span 모델(F2 0.868)과 v6 span 모델(F2 0.881)은 다른 validation에서 잰 숫자라 바로 비교할 수 없습니다. 두 모델을 같은 셋(v1 validation과 v6의 출처별 validation)으로 다시 채점하는 명령을 Colab 노트북 맨 위 셀에 넣어 두었습니다([`scripts/score_span_sources.py`](../../scripts/score_span_sources.py)). 12-08에는 Colab 무료 GPU 할당량이 바닥나 돌리지 못했습니다. 할당량이 돌아오면 그 셀을 실행하고 Drive 연결을 허용합니다. 결과는 Drive `promptguard-runs/v5-v6-span-compare.json`에 남습니다.

## 올리지 않은 것

- GitHub LFS 무료 한도(10GiB) 때문에, v1 span mmBERT-base bundle(`span-traj-combined-mmbert-base`)은 올리지 않고 Drive `promptguard-runs/publish-tc/`에만 둡니다. v6 span 모델이 이를 대신합니다.
