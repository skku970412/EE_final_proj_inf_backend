# 번호판 인식 연동 · FastAPI 프록시와 추론 서버

클라이언트가 보낸 이미지를 예약 시스템의 API에서 받아 별도 YOLOv8·Tesseract 서버에 전달합니다. 두 서비스를 분리해 인식 단계의 오류와 서버 간 통신 오류를 따로 확인할 수 있습니다.

| 서비스 | 기본 포트 | 요청 경로 | 구현 |
| --- | ---: | --- | --- |
| 클라이언트용 프록시 | 8000 | `POST /api/license-plates` | [backend/app.py](backend/app.py) |
| 번호판 검출 및 OCR | 8001 | `POST /v1/recognize` | [ai/app/main.py](ai/app/main.py) |

## 로컬 실행

시스템에 Tesseract 실행 파일이 필요합니다. 이 저장소에는 [YOLO 가중치](models/license_plate/)와 [한국어·영어·방향 감지 언어 데이터](tessdata/)가 포함되어 있습니다.

```sh
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt -r ai/requirements.txt
python -m uvicorn ai.app.main:app --port 8001
```

두 번째 터미널에서 저장소 루트로 이동해 프록시를 시작합니다.

```sh
venv/bin/python -m uvicorn backend.app:app --port 8000
```

세 번째 터미널에서 두 서버의 상태를 조회하고 테스트 이미지를 보냅니다. 두 서버를 따로 실행하면 어느 단계에서 응답이 지연되는지 각 터미널의 로그로 구분할 수 있습니다.

```sh
curl http://127.0.0.1:8001/healthz
curl http://127.0.0.1:8000/healthz
venv/bin/python sample_client.py samples/example.jpg
```

## 요청 실패 시

- 추론 서버가 뜨지 않으면 `tesseract --version`과 `MODEL_BASE_DIR`, `MODEL_PATH`, `TESSDATA_DIR`를 확인합니다.
- 추론만 성공하면 [프록시 설정](backend/config.py)의 `AI_SERVICE_URL`이 실제 추론 서버 주소와 같은지 확인합니다. 추론 서버 포트를 바꾼 경우에도 이 값을 맞춰야 합니다.
- 두 경로 모두 `image` 필드로 이미지 파일을 받습니다. [샘플 클라이언트](sample_client.py)의 `--url`과 `--timeout`으로 요청 주소와 대기 시간을 조정할 수 있습니다.

[실행 스크립트](scripts/run_all.sh) · [모델 코드](ai/app/model.py) · [샘플 응답](response.json)
