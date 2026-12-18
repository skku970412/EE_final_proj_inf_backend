# 번호판 인식 연동 · FastAPI 프록시와 추론 서버

클라이언트가 보낸 이미지를 예약 시스템의 API에서 받아 별도 YOLOv8·Tesseract 서버에 전달합니다. 두 서비스를 분리해 인식 단계의 오류와 서버 간 통신 오류를 따로 확인할 수 있습니다.

## 1. 이미지 한 장의 전달 경로

클라이언트는 `image` 필드에 이미지 파일을 담습니다. 프록시가 파일 형식과 길이를 검사하고, 추론 서버가 반환한 JSON을 클라이언트에 전달합니다.

| 서비스 | 기본 포트 | 요청 경로 | 구현 |
| --- | ---: | --- | --- |
| 클라이언트용 프록시 | 8000 | `POST /api/license-plates` | [backend/app.py](backend/app.py) |
| 번호판 검출 및 OCR | 8001 | `POST /v1/recognize` | [ai/app/main.py](ai/app/main.py) |

## 2. 두 프로세스 실행하기

### 터미널 1 · 추론 서버

시스템에 Tesseract 실행 파일이 필요합니다. 이 저장소에는 [YOLO 가중치](models/license_plate/)와 [한국어·영어·방향 감지 언어 데이터](tessdata/)가 포함되어 있습니다.

```sh
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt -r ai/requirements.txt
python -m uvicorn ai.app.main:app --port 8001
```

### 터미널 2 · 예약 서버용 프록시

저장소 루트에서 실행합니다.

```sh
venv/bin/python -m uvicorn backend.app:app --port 8000
```

### 터미널 3 · 연결 확인

저장소 루트에서 두 서버의 상태를 조회한 뒤 프록시를 통해 이미지를 보냅니다.

```sh
curl http://127.0.0.1:8001/healthz
curl http://127.0.0.1:8000/healthz
venv/bin/python sample_client.py samples/example.jpg
```

## 3. 같은 파일로 프록시 우회 시험

프록시 호출이 실패하면 같은 파일을 추론 서버로 직접 보냅니다.

```sh
venv/bin/python sample_client.py samples/example.jpg --url http://127.0.0.1:8001/v1/recognize
```

| 직접 호출 | 프록시 호출 | 우선 확인할 대상 |
| --- | --- | --- |
| 성공 | 성공 | 두 응답의 `plate`와 `bbox`를 비교합니다. 처리 시간은 호출마다 달라질 수 있습니다. |
| 성공 | 실패 | 프록시의 추론 서버 주소와 시간 제한을 확인합니다. |
| 실패 | 실패 | 모델 로딩, 언어 데이터, 이미지 형식부터 확인합니다. |

## 4. 설정과 예외 처리

`AI_SERVICE_URL`은 `http://127.0.0.1:8001`처럼 기본 주소까지만 지정합니다. [프록시 코드](backend/app.py)가 `/v1/recognize`를 붙입니다.

- 추론 서버가 뜨지 않으면 `tesseract --version`과 `MODEL_BASE_DIR`, `MODEL_PATH`, `TESSDATA_DIR`를 확인합니다.
- 추론만 성공하면 [프록시 설정](backend/config.py)의 `AI_SERVICE_URL`이 실제 추론 서버 주소와 같은지 확인합니다. 추론 서버 포트를 바꾼 경우에도 이 값을 맞춰야 합니다.
- 두 경로 모두 `image` 필드로 이미지 파일을 받습니다. [샘플 클라이언트](sample_client.py)의 `--url`과 `--timeout`으로 요청 주소와 대기 시간을 조정할 수 있습니다.

[실행 스크립트](scripts/run_all.sh) · [모델 코드](ai/app/model.py) · [샘플 응답](response.json)
