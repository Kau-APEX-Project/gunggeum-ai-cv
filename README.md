# exp_field_002

## 모델 및 데이터

EfficientNet-B0 기반의 60개 전각 분류 모델이다.

FP32 모델은 `full50 epoch 14` 모델로, 현장 데이터 확장 모델을 기반으로 현장 데이터 샘플링 확률을 50%로 설정하여 추가 학습한 모델이다.
학습에는 Combined 데이터 2,554장과 현장 데이터 505장이 사용되었다.

평가 데이터셋은 `combined_plus_field`이며, 총 718장으로 구성된다(Combined 검증 데이터 568장 + 현장 검증 데이터 150장).
본 데이터셋은 개발 단계의 성능 평가를 위한 데이터셋이다.
이미지는 RGB 형식의 320×320 PNG 파일이며, `labels.csv`에 정의된 정답 레이블을 기준으로 결과를 평가한다.

양자화 보정(Calibration) 데이터셋은 학습 데이터 중 337장을 사용하며, Combined 240장과 현장 데이터 97장으로 구성된다.
원본 선택 순서는 `calibration/manifest.json`에 기록되어 있다.

- 선택 시드(Seed): `20261030`
- 클래스별 최대 선택 수: Combined 최대 4장, 현장 데이터 최대 2장
- Calibration 과정에서는 데이터 증강이나 가중치 업데이트를 수행하지 않는다.
- Calibration 이미지와 평가 이미지 사이에는 SHA-256 파일 해시가 일치하는 이미지가 없다.

## 모델 구성

| 파일명                          | 적용 방식                                                                |
| ------------------------------- | ------------------------------------------------------------------------ |
| `exp_field_002_fp32.onnx`       | FP32 원본 모델                                                           |
| `exp_field_002_weightfp16.onnx` | 조건에 맞는 FLOAT 배열을 FP16으로 저장하고, 연산 시 FP32로 변환(Cast)    |
| `exp_field_002_fp16.onnx`       | 내부 연산을 FP16으로 변환하고, 입력과 출력은 FP32 유지                   |
| `exp_field_002_weightint8.onnx` | 출력 채널별 INT8 가중치 양자화 적용, DequantizeLinear를 통해 FP32로 복원 |
| `exp_field_002_int8.onnx`       | 가중치와 활성화 값을 모두 양자화하는 정적 INT8 PTQ 적용(QDQ 방식)        |

네 가지 양자화 모델은 모두 동일한 FP32 모델을 원본으로 사용하여 각각 독립적으로 변환했다.

**가중치 FP16 변환**

- 원소 개수가 64개 이상인 FLOAT 배열을 대상으로 한다.
- 배열의 절댓값이 65504 이하인 경우에만 FP16으로 변환한다.
- 연산 과정에서 FP32로 다시 변환한다.

**가중치 INT8 변환**

- 출력 채널별 Per-Output-Channel 방식으로 양자화한다.
- 스케일(Scale)은 `absmax / 127`로 계산한다.
- 반올림(Rounding) 후 [-127, 127] 범위로 클리핑(Clipping)한다.
- Zero-point는 0으로 설정한다.
- DequantizeLinear를 통해 FP32로 복원한다.

**정적 INT8 PTQ**

- ONNX Runtime의 `quantize_static`을 사용한다.
- QDQ(Quantize-Dequantize) 방식을 적용한다.
- 가중치와 활성화 값 모두 QInt8을 사용한다.
- `per_channel=True`로 설정한다.
- MinMax 방식으로 양자화 범위를 결정한다.
- Conv, Gemm, MatMul 연산을 양자화 대상으로 지정한다.

## 실행 방법

Python 3.12 사용을 권장한다. ZIP 파일의 압축을 해제한 후 해당 폴더에서 터미널을 실행한다.

**1. 가상환경 생성 및 라이브러리 설치**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. 전체 모델 평가**

```powershell
.venv\Scripts\python.exe evaluate.py
```

GPU나 PyTorch 없이 CPU만으로 평가할 수 있다.

**3. 특정 모델만 평가**

```powershell
.venv\Scripts\python.exe evaluate.py --model weightint8
```

사용 가능한 모델 옵션은 다음과 같다.

- `fp32`
- `weightfp16`
- `fp16`
- `weightint8`
- `int8`

**4. 모델 변환 및 재평가**

```powershell
.venv\Scripts\python.exe convert_models.py
.venv\Scripts\python.exe evaluate.py --reconverted
```

변환된 모델은 `converted_models` 폴더에 저장되며, 기존에 제공된 모델 파일은 유지된다.

**5. 현장 데이터만 평가**

현장 검증 사진 150장에 대해 전체 모델을 평가하려면 다음과 같이 실행한다.

```powershell
.venv\Scripts\python.exe evaluate.py --dataset field
```

현장 150장에서 FP32 모델만 평가하려면 다음과 같이 실행한다.

```powershell
.venv\Scripts\python.exe evaluate.py --dataset field --model fp32
```

`--dataset` 옵션은 `all`(전체 718장), `field`(현장 150장), `combined`(Combined 568장)을 지원한다. 옵션을 생략하면 기존과 동일하게 전체 718장을 평가한다. `--reconverted`와 함께 사용할 수도 있다.

현장 평가 결과는 `results/field/`에 저장하며, 특정 모델을 지정하면 `results/field/모델이름/`에 저장한다. Combined만 평가한 결과는 `results/combined/`에 저장한다. 재변환 모델을 평가하면 이 경로 앞에 `results/reconverted/`를 사용한다(예: `results/reconverted/field/fp32/`). 각 결과 폴더에는 `summary.csv`, `predictions_*.csv`, `run_info.json`이 생성된다. 기존 전체 평가 결과와 별도로 저장하지만, 같은 옵션으로 재실행하면 해당 결과 파일은 갱신된다.

## 파일 구성 및 전처리

| 파일 및 폴더                | 설명                                                   |
| --------------------------- | ------------------------------------------------------ |
| `convert_models.py`         | 네 가지 모델 변환 구현 코드                            |
| `evaluate.py`               | 모델 추론 및 Top-1/2/3 성능 평가 코드                  |
| `models/`                   | ONNX 모델 5개                                          |
| `data/images/`              | combined_plus_field 평가 이미지                        |
| `data/labels.csv`           | 이미지 경로, 레이블, 한글 전각명, SHA-256 정보         |
| `classes.json`              | 출력 인덱스와 전각명 매핑 정보                         |
| `calibration/`              | 정적 PTQ를 위한 이미지 및 순서가 기록된 manifest       |
| `results/summary.csv`       | 718장에 대한 정답 수 및 정확도 결과                    |
| `results/predictions_*.csv` | 이미지별 후보 클래스, Softmax 점수 및 정답 여부        |
| `results/run_info.json`     | 실행 환경 버전 및 모델·데이터 해시 정보                |
| `results/reconverted/`      | 변환 해시 및 재생성 모델의 평가 결과                   |
| `results/by_domain.csv`     | Combined, 현장 데이터, combined_plus_field별 성능 지표 |

**입력 전처리 설정**

| 항목             | 설정                     |
| ---------------- | ------------------------ |
| 이미지 색상 형식 | RGB                      |
| 정규화           | 0~1 범위로 변환 (`/255`) |
| Mean             | `[0.485, 0.456, 0.406]`  |
| Std              | `[0.229, 0.224, 0.225]`  |
| 입력 데이터 형식 | FP32                     |
| 입력 텐서 형태   | NCHW `[1, 3, 320, 320]`  |
| 모델 출력        | 60개 클래스의 Logits     |

모델은 60개 클래스에 대한 Logits를 출력하며, 이를 내림차순으로 정렬하여 Top-1, Top-2, Top-3 후보를 결정한다.
Softmax 점수는 모델의 예측 신뢰도를 나타내는 참고값이며, 실제 정답일 확률을 보장하지 않는다.
평가를 실행할 때마다 결과 파일이 새로 작성된다. 실행 환경에 따른 연산 차이로 인해 결정 경계에 가까운 예측 결과는 달라질 수 있다.

## 측정 결과

총 718장의 평가 데이터를 기준으로 측정한 모델별 성능은 다음과 같다.

| 모델        |            Top-1 |            Top-2 |            Top-3 |
| ----------- | ---------------: | ---------------: | ---------------: |
| FP32        | 92.76% (666/718) | 95.26% (684/718) | 96.66% (694/718) |
| Weight FP16 | 92.76% (666/718) | 95.26% (684/718) | 96.66% (694/718) |
| FP16        | 92.76% (666/718) | 95.26% (684/718) | 96.66% (694/718) |
| Weight INT8 | 92.34% (663/718) | 95.54% (686/718) | 96.52% (693/718) |
| Static INT8 | 66.02% (474/718) | 77.58% (557/718) | 83.70% (601/718) |

동일한 환경에서 모델 변환을 반복 실행한 결과, 생성된 모델 파일은 바이트 단위까지 동일했다.
