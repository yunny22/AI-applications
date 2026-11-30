# 13주차 — 모델 경량화와 안전 장치

E2E 조향 정책의 CPU 추론 지연을 측정하고, INT8 정적 양자화와 분포 밖(OOD) 입력 감지, 폴백 및 조향 변화율 제한을 실험했습니다.

## 자료

| 파일 | 내용 |
|---|---|
| [Week13_demo.ipynb](Week13_demo.ipynb) | 실습 노트북 |
| [quantization.csv](quantization.csv) | FP32와 두 INT8 캘리브레이션의 크기, 지연, MAE, 주행 점수 |
| [ood_scores.png](ood_scores.png) | 정상·저조도·노이즈 등 입력의 OOD 점수 분포 |
| [safety.csv](safety.csv) | 안전 래퍼 적용 전후의 주행 점수, 완주율, 저크, 폴백 비율 |
| [self_eval.json](self_eval.json) | ONNX 배포 점검 및 L1~L5 자가 평가 |
| [my_policy_w13.onnx](my_policy_w13.onnx) | 배포 점검에 사용한 FP32 조향 정책 |
| [policy_int8_basic.onnx](policy_int8_basic.onnx), [policy_int8_rand.onnx](policy_int8_rand.onnx) | 기본·랜덤화 캘리브레이션으로 양자화한 조향 정책 |

## 실험 결과

- INT8 양자화 후 파일 크기는 988 KB에서 267 KB로 줄었습니다. 양자화 비교에서 p99 지연은 FP32 0.943 ms, 기본 INT8 0.324 ms, 랜덤화 INT8 0.301 ms였습니다. 세 모델의 L1, 저조도, L3 점수는 각각 89.5, 19.3, 87.0으로 같았습니다.
- 안전 래퍼를 적용했을 때 L1과 L3의 저크가 줄었고, 저조도 완주율은 43%에서 21%로 떨어졌습니다.
- 최종 FP32 정책은 별도의 배포 점검을 통과했고, 이때 기록된 p99 지연은 5.615 ms였습니다. L1~L5 점수는 89.5, 82.6, 87.0, 44.4, 26.4였습니다.

## 노트북 실행

첫 코드 셀의 `PROJECT_DIR`을 자신의 실습 폴더로 설정합니다. `tinytrack.py` 0.3.1 이상과 PyTorch 정책 가중치가 필요합니다. 노트북은 `outputs/week07/my_policy_v2.pt`, `outputs/week06/my_policy_v1.pt` 순서로 찾고, 둘 다 없으면 `models/base_pilotnet.pt`로 미세조정합니다. 실행 결과는 `outputs/week13`에 저장됩니다.
