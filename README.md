# 도심 군집 드론의 통신 단절 사전 예측과 중계 재배치

**AI-based communication outage prediction and relay repositioning for UAV swarms in urban search missions**

명지대학교 정보통신공학과 캡스톤디자인 II (2026년 2학기) · 김민찬, 윤태우, 안서현

도심 수색 임무에서 건물 차폐와 전파 간섭 때문에 드론 사이 통신이 끊기기 **전에** 이를 예측하고, 중계 드론을 미리 옮겨 수색망을 유지하는 시스템입니다. 실제 드론 대신 한국 도심의 실제 건물 지도 위에서 비행, 전파, 패킷 중계를 함께 계산하는 시뮬레이터를 직접 만들어 검증했습니다.

## 핵심 결과

학습에 쓰지 않은 서울 11개 지역, 132개 조건(지도 × 수색 방향 × 간섭 종류)에서 **단절이 생긴 뒤 복구하는 기존 연구 방식**과 비교했습니다. 대괄호는 지도 단위 부트스트랩(4,000회) 95% 구간입니다.

| 지표 (비행당) | 사후 복구 | 본 시스템 | 차이 |
| --- | ---: | ---: | ---: |
| 새 단절 | 11.84건 | 7.01건 | **−41%** [−9.64, −0.41건] |
| 누적 단절 시간 | 69.2초 | 41.1초 | −41% |
| 10초 이상 긴 단절 | 1.67건 | 0.96건 | −42% |
| 수색망 연결 시간 비율 | 97.60% | 98.54% | +0.94%p |
| 0.25초 안에 도착한 패킷 | 95.80% | 97.38% | +1.58%p |
| 임무 완주 | 124/132 | 127/132 | +3 |
| 안전 검사 위반 | 0 | 0 | |

- 경보는 실제 단절 925건 중 493건(53.3%)을 3~7초 전에 알렸고, 경보 정밀도는 61.0%였습니다.
- 단절 1건의 평균 길이는 거의 같았고(5.66초 → 5.56초), 차이는 **단절 횟수**에서 나왔습니다. 끊긴 뒤 옮기는 방식으로는 단절 자체를 막을 수 없다는 점을 보여 줍니다.
- 등록 지도 845곳, 893개 조건에서 비행 전 배치 계획을 더하면 기존 8대 배치보다 누적 단절이 47.4% 줄었습니다(학습 지역 포함).

## 시스템 구성

![최종 시스템 흐름](docs/figures/system_flow.png)

| 단계 | 방법 |
| --- | --- |
| 시뮬레이터 | 브이월드 GIS 건물과 OpenStreetMap으로 400 m × 400 m 3차원 지도 생성. 자유공간 경로손실 + Bullington 회절, 외부 간섭원, 2.4 GHz 시분할 송신, 다중 홉 패킷 중계 |
| 비행 전 계획 | 기준 경로를 모의 비행해 여유 6 dB 미만 구간을 찾고, 중계기 한 대 고정 배치와 한 대의 구간별 상승(55~80 m)을 선택 |
| 단절 예측 | 링크별 Transformer가 최근 20초 관측으로 다음 8초의 단절 시작 시점(17구간)을 예측. 전체망 위험 75%, LightGBM 17.5%, 물리 점수 7.5%로 선행 위험 점수 산출 |
| 재배치 | MAPPO(CTDE) 정책이 안전 검사를 통과한 이동 후보 최대 8개 중 하나를 0.5초마다 선택. 예측기와 정책을 공동학습(파라미터 72,075개) |

![경보와 단절 예시](docs/figures/alert_example.png)

용산전자상가 간헐 간섭 비행에서 선행 위험 점수가 607.0초에 기준을 넘었고, 6.5초 뒤 실제로 수색망 여유가 0 dB 아래로 떨어졌습니다.

## 개발 과정에서 배운 것

- **모델보다 데이터와 문제 정의**: 초기에 GRU, TCN, Transformer를 같은 조건으로 비교했을 때 AP가 0.115~0.121로 거의 같았고 로지스틱 회귀(0.119)와도 차이가 없었습니다. 지도를 5곳에서 45곳으로 늘리고, 비콘과 지도 기반 미래 차폐 정보를 입력에 더하자 AP가 0.2575에서 0.6850으로 올랐습니다.
- **정확한 경보보다 제때 오는 경보**: 중계 드론이 움직일 시간이 필요하므로, 정답을 "구간 안에 단절이 있는가"에서 "다음 단절이 언제 시작되는가"로 바꾸고 예측 주기를 3초에서 0.5초로 줄였습니다.
- **원인 분석**: 새 단절 2,572건 중 84.95%가 신호가 갑자기 떨어지는 급락형이거나 혼합형이었고, 급락형 1,676건 중 1,670건은 건물 손실 항을 빼면 회복됐습니다. 이를 근거로 비행 전 고도·고정 중계 계획을 추가했습니다.

## 결과 분석 대시보드

![대시보드 사건 분석 화면](docs/figures/dashboard_event.jpg)

비행 기록을 3차원 지도에서 재생하며 단절 발생부터 명령, 중계 드론 이동, 재연결까지 사건별로 따라갈 수 있습니다(NiceGUI, WebGL, SQLite).

## 실행

실행용 묶음에는 최종 코드와 고정 30회차 가중치, 시뮬레이션 지도 845개, 재실행용 조건 893개가 들어 있습니다. [실행용 ZIP 다운로드](https://github.com/MinchanKim1215/AI-Based-Communication-Outage-Prediction-and-Repositioning-for-UAVs/releases/download/final-v1-submission-20261208/Capstone_Final_V1_Submission_20261208.zip) · [릴리스 안내](https://github.com/MinchanKim1215/AI-Based-Communication-Outage-Prediction-and-Repositioning-for-UAVs/releases/tag/final-v1-submission-20261208)

최신 실행용 묶음을 풀고 Windows 64비트 Python 3.12로 `01_setup.cmd`를 한 번 실행합니다. `02_evaluate.cmd`에서 지도를 선택하거나 아래 명령으로 설치를 확인합니다.

```powershell
.\02_evaluate.cmd --verify
.\02_evaluate.cmd --seconds 24
.\02_evaluate.cmd --list-maps 광주
```

## 최종 코드

| 구성 | 소스 |
| --- | --- |
| 기본 실행 진입점 | [fly.py](final_v1/fly.py), [submission.py](final_v1/halfsec_main/submission.py) |
| 비행 전 중계 위치 및 고도 선정 | [planned_eight.py](final_v1/halfsec_main/planned_eight.py) |
| Transformer 예측과 PPO 후보 선택 | [model.py](final_v1/halfsec_joint/model.py), [mission.py](final_v1/halfsec_joint/mission.py) |
| 통과 비행과 이동 안전 검사 | [navigation_pass.py](final_v1/halfsec_main/navigation_pass.py), [motion_pass.py](final_v1/halfsec_main/motion_pass.py) |

수평 재배치는 0.5초마다 판단합니다. 수색기는 통신을 확인한 뒤 차폐 구간을 통과하며, 직선 수색 구간에서는 중간 지점을 연속으로 지나갑니다.

[실행 구조와 제어 설정](final_v1/halfsec_main/README.md) · [이전 보고자료를 포함한 공유판](https://github.com/MinchanKim1215/AI-Based-Communication-Outage-Prediction-and-Repositioning-for-UAVs/tree/e7f4517a83949f2a955df3dcaa041e939328364c)

## 팀과 역할

| 이름 | 역할 |
| --- | --- |
| 김민찬 | 시뮬레이터 구현, 단절 예측 모델 개발, 예측–재배치 공동학습, 최종 코드 취합, 최종 발표 |
| 윤태우 (팀장) | 실제 GIS 기반 도심 지도 구축, 이동계획 공유로 예측 입력 개선, 결과 분석 대시보드 개발 |
| 안서현 | 통신 장애 복구 규칙 개발, 최종 검증과 기존 연구 방식 비교 실험 |

개발 환경: Python 3.12, PyTorch 2.9 (CUDA 12.8), LightGBM, NumPy·SciPy·Numba, Shapely · RTX 4070 SUPER

모든 결과는 시뮬레이션 결과이며 실제 기체 비행은 하지 않았습니다.
