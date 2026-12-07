# 캡스톤 디자인 II Final V1

도심 협동 수색에서 드론 편대의 통신 단절을 미리 탐지하고 중계 위치를 조정하는 시뮬레이션입니다. 수색기 3대와 중계기 5대를 사용합니다.

## 실행

실행용 묶음에는 최종 코드와 고정 30회차 가중치, 시뮬레이션 지도 845개, 재실행용 조건 893개가 들어 있습니다. [실행용 ZIP 다운로드](https://github.com/MinchanKim1215/capstone-final-v1/releases/download/final-v1-submission-20261208/Capstone_Final_V1_Submission_20261208.zip) · [릴리스 안내](https://github.com/MinchanKim1215/capstone-final-v1/releases/tag/final-v1-submission-20261208)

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

[실행 구조와 제어 설정](final_v1/halfsec_main/README.md) · [이전 보고자료를 포함한 공유판](https://github.com/MinchanKim1215/capstone-final-v1/tree/e7f4517a83949f2a955df3dcaa041e939328364c)
