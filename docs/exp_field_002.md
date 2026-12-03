# exp_field_002 모델 변환과 평가

동일한 FP32 모델에서 가중치 FP16, 내부 연산 FP16,
가중치 INT8, 정적 INT8 PTQ를 각각 생성하고 정확도를 평가합니다.

평가 데이터는 Combined 568장과 현장 검증 150장을 합친 총 718장입니다.

## 실행 패키지

코드·모델·평가 사진·캘리브레이션 자료가 포함된 전체 패키지입니다.

[실행 패키지 다운로드](https://drive.google.com/file/d/1HcE3d3Fay1NLNZ5kvBRVTOYpvakrbM5B/view?usp=sharing)

패키지를 내려받고 압축을 푼 뒤, convert_models.py와
evaluate.py가 있는 폴더에서 터미널을 엽니다.

GitHub에서 받은 코드로 실행하려면 패키지의 models, data,
calibration 폴더를 저장소의 evaluate.py와 같은 위치에 복사합니다.

## 실행 방법

Windows와 Python 3.12 기준입니다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe evaluate.py
```

위 명령은 제공된 모델 5개를 CPU에서 평가합니다.

FP32 원본에서 네 가지 변환을 다시 수행하고 평가하려면 다음 명령을 실행합니다.

```powershell
.venv\Scripts\python.exe convert_models.py
.venv\Scripts\python.exe evaluate.py --reconverted
```

변환 모델은 converted_models 폴더에 저장되며,
models 폴더의 기존 모델은 유지됩니다.

## 주요 파일

| 파일·폴더 | 역할 |
|---|---|
| convert_models.py | 네 가지 모델 변환 |
| evaluate.py | 전체 718장에 대한 Top-1·2·3 평가 |
| classes.json | 모델 출력 번호와 전각 이름 연결 |
| requirements.txt | 필요한 Python 패키지 |
| models/ | 제공된 ONNX 모델 |
| data/ | 평가 사진과 정답 목록 |
| calibration/ | 정적 INT8 변환에 사용하는 사진과 목록 |

## 평가 결과 파일

| 파일 | 내용 |
|---|---|
| results/summary.csv | 모델별 정답 수와 정확도 |
| results/predictions_*.csv | 사진별 예측 후보와 정답 여부 |
| results/run_info.json | 실행 환경과 모델·데이터 해시 |
| results/reconverted/ | 재변환 모델의 검증·평가 결과 |
