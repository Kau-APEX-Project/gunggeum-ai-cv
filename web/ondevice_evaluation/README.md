# 프론트 연동 및 온디바이스 평가

## 목적
실제 카메라 프론트에 연결한 FP16·INT8 속도 비교 기능과, 동일한 두 모델의 718장 정확도 점검 페이지를 공유합니다. 최종 서비스용 모델 교체 패키지는 별도 작업입니다.

## 구성
- speed/src: 기존 React 프론트에 추가할 속도 비교 모듈·화면·스타일
- speed/integration_reference: 당시 프론트 연결 파일 3개의 참고본. 최신 파일을 덮어쓰지 않습니다.
- speed/public/camera: 두 모델의 클래스 매핑
- accuracy/public/camera-accuracy: 별도 정확도 측정 페이지
- accuracy/test.mjs: 정확도 집계 검증
- results.md: 기존 휴대폰 측정 결과와 해석 범위

## 외부 실행 자료
모델·평가 사진·ONNX Runtime Web 실행 라이브러리는 별도 실행 패키지로 관리합니다. 아래 자료를 준비한 뒤 각 기능의 경로에 배치해야 실행할 수 있습니다.

| 기능 | 외부 패키지 | 다운로드 위치 |
|---|---|---|
| 속도 비교 | frontend_final_20261127.zip | 팀 드라이브 링크 등록 필요 |
| 정확도 측정 | accuracy_handoff_20261129.zip | 팀 드라이브 링크 등록 필요 |

frontend_final 패키지는 실행 자산을 가져오는 용도로 사용합니다. 비교 화면 코드는 이 폴더의 저장 기능 수정본을 사용합니다. 로컬 5개 모델 실험 패키지 exp_field_002_webgpu_wasm은 이 두 자료의 대체 파일이 아닙니다.

## 속도 비교 기능 적용
1. 기존 React/Vite 프론트에서 작업 브랜치를 생성합니다. 독립 실행 프로젝트가 아니므로 본 폴더에서 npm install을 실행하지 않습니다.
2. speed/src의 파일을 프론트의 src에 같은 상대경로로 추가합니다.
3. speed/public/camera의 두 매핑 JSON을 public/camera에 추가합니다.
4. 외부 frontend_final 패키지의 public/camera에서 weightfp16.onnx, weightint8.onnx, ort 폴더를 같은 위치로 복사합니다. ONNX Runtime Web 1.30.0 자산을 사용합니다.
5. integration_reference의 세 파일은 연결 부분만 최신 프론트에 반영합니다.
   - App.tsx: 기존 AppProvider 안에 CameraComparePanel을 한 번 렌더링합니다.
   - cameraStore.ts: releaseCameraForComparison, showComparisonPhoto, showComparisonCandidates를 연결하고, cameraCompare=1일 때 일반 카메라의 enterCamera 초기화를 건너뜁니다.
   - Camera.tsx: 비교 결과에 맞는 화면으로 전환하고, 후보가 DOM에 반영된 후 acknowledgeComparisonPaint를 호출합니다. 이 연결이 없으면 표시 완료 측정이 정상 종료되지 않습니다.
6. 기존 프로젝트의 빌드 명령으로 확인하고 HTTPS로 배포합니다. /?cameraCompare=1 접속 후 카메라 화면을 엽니다.

같은 사진 7장을 사용합니다. 첫 회차는 FP16부터, 다음 회차는 INT8부터 실행합니다. 첫 사진과 나머지 사진을 구분하고 반복 값은 2~7번째 사진 6장의 중앙값으로 비교합니다. 최초 조건 비교는 새 비공개 세션으로 하되 이 조치가 OS/GPU의 모든 캐시를 제거하지는 않습니다.
모델 준비·다운로드·전처리·AI 추론·사진 처리 전체 시간을 구분합니다. 전체 준비와 첫 사진 처리 전체 시간만 합산하며 하위 시간을 다시 더하지 않습니다.

## 정확도 페이지 적용
1. accuracy/public/camera-accuracy를 프론트 public/camera-accuracy에 추가합니다.
2. 외부 accuracy_handoff 패키지의 같은 폴더에서 images, ort, weightfp16.onnx, weightint8.onnx를 복사합니다.
3. 원본 manifest와 사진·모델을 변경하지 않습니다. 718장, Combined 568/field 150 구분과 해시를 검사합니다.
4. 기존 VitePWA workbox 설정에 globIgnores의 '**/camera-accuracy/**'와 navigateFallbackDenylist의 /^\/camera-accuracy\//를 추가합니다. 기존 배열·설정은 유지합니다. 속도용 자산도 '**/camera/**'로 선캐시 대상에서 제외합니다.
5. 빌드·배포 후 /camera-accuracy/index.html에 접속합니다. 평가 사진도 URL로 접근 가능해지므로 개발용 페이지로 관리하고 일반 서비스 메뉴에는 노출하지 않습니다.
6. 시작 버튼 한 번으로 두 모델을 순차 평가하고 JSON 1개를 저장합니다. 화면을 켜두고 새로고침하지 않습니다. 718장을 처리하지 못한 범위는 미완료로 표시됩니다.

로컬 단독 확인은 accuracy/public에서 python -m http.server 8768 실행 후 http://localhost:8768/camera-accuracy/index.html로 접속합니다. 필요한 외부 자산을 먼저 배치해야 합니다.

## 결과 저장
CameraComparePanel.tsx와 정확도 측정 페이지는 navigator.share에 의존하지 않고 JSON 다운로드·전체 복사·원문 확인 경로를 제공합니다. iOS에서 다운로드가 열리기만 하면 파일 앱에 저장하거나 원문을 복사합니다. 메신저 본문은 길이 제한으로 잘릴 수 있으므로 파일 자체를 전달합니다.

## 테스트
저장소 루트에서 실행합니다 (Node.js 필요).

```sh
node --test web/ondevice_evaluation/speed/src/camera/deviceCompare/camera.test.mjs web/ondevice_evaluation/speed/src/camera/deviceCompare/compare.test.mjs web/ondevice_evaluation/speed/src/camera/deviceCompare/hash.test.mjs
node web/ondevice_evaluation/accuracy/test.mjs
```
React 화면은 적용 대상 프론트의 의존성과 문맥을 필요로 합니다. 기존 프로젝트에서 타입 검사·빌드와 화면 연결 확인을 추가 수행합니다.

## 구현 범위
속도 비교는 기존 React 카메라 화면에 연결하며, 정확도 검증은 별도 페이지에서 수행합니다. 모델·평가 사진·정답 목록은 기존 실험 자료를 사용합니다. @vite-ignore는 실행 시 불러오는 ONNX Runtime Web 모듈의 동적 import를 처리하는 지시문입니다.
