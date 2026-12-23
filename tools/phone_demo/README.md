# 폰 시연 (C 방식)

폰을 카메라로 쓰고, 인식은 PC가 맡는 시연용 웹페이지와 서버입니다. 앱 설치는 필요 없습니다.

```
폰 브라우저 (static/)                                      PC (server.py)
카메라 → MediaPipe Holistic JS → 관절 좌표 ── WebSocket /ws ──→ SignPipeline (앱과 같은 인식·판정)
                     화면에 결과 표시 ←────────── 결과 (상태, 안내 문구, 노란 선) ──┘
```

- 카메라 영상은 폰 밖으로 나가지 않습니다. 좌표(프레임당 약 3KB)만 보냅니다.
- 판정은 데스크톱 앱과 똑같은 `tools/pipeline` `SignPipeline(form_check=True)`이 합니다.
- 시연용이라 **한 번에 한 기기만** 연결할 수 있습니다. 다른 기기가 접속하면 이전 기기의 연결이 끊깁니다.

## 1. 설치

```powershell
.venv\Scripts\pip install -r requirements.txt     # fastapi, uvicorn, websockets, httpx 추가됨
```

## 2. 서버 켜기 (프로젝트 루트에서)

```powershell
.venv\Scripts\python.exe -m tools.phone_demo.server            # 기본 포트 8000
```

처음 접속하면 모델을 불러오느라 몇 초(약 3~10초) 걸립니다.

## 3-a. PC에서 먼저 시험하기

PC 브라우저(Chrome)에서 <http://localhost:8000> 을 엽니다. `localhost`는 HTTPS가 아니어도 카메라가 켜집니다.

## 3-b. 폰에서 접속하기 (HTTPS 필요)

폰 브라우저는 **HTTPS 주소에서만** 카메라를 켭니다. `http://192.168.x.x:8000`으로는 카메라가 켜지지 않습니다.
가장 쉬운 방법은 무료 터널로 임시 HTTPS 주소를 만드는 것입니다. 서버를 켠 채로 **새 터미널**에서 실행하세요.

**cloudflared (계정 필요 없음, 추천)**

```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8000
```

출력에 나오는 `https://<임의 이름>.trycloudflare.com` 주소를 폰에서 엽니다. 끄면 주소가 사라지고, 다시 켜면 새 주소가 나옵니다.

**ngrok (가입 필요)**

```powershell
ngrok http 8000
```

> 주소를 아는 사람은 누구나 접속할 수 있으니 시연이 끝나면 터널을 꺼 주세요.
> PC가 켜져 있어야 하고, 폰과 PC가 같은 와이파이일 필요는 없습니다.

## 4. 사용 순서

1. **카메라 켜고 시작**을 누르고 카메라 권한을 허용합니다.
2. 영어 수어(ASL)를 하거나, 단어 버튼을 눌러 바로 고릅니다.
3. 한국수어 안내 영상을 보거나 건너뜁니다.
4. 3초 카운트다운 뒤 한국수어를 합니다. 손을 **노란 선 위로** 올렸다가 내리면 한 동작으로 잘려 판정됩니다.

폰은 세워서 가슴~머리가 다 보이게, 1~1.5m 떨어진 곳에 두면 가장 잘 됩니다.

## 4-1. PC로 같이 보기 (관전 화면)

폰을 연결한 상태에서 **서버 PC의 브라우저**로 <http://localhost:8000/view> 를 엽니다.

- 서버가 받은 관절 골격, 노란 선, 녹화 표시, 카운트다운, 현재 단계, 안내 문구, 마지막 인식 결과(ASL 확신도 / KSL 거리 비율), 안내 영상, 기록이 보입니다.
- **보기 전용**이라 폰 연결을 끊지 않습니다. 조작은 폰에서 합니다. (`localhost:8000` 첫 화면을 열면 폰 연결이 끊기니 `/view`를 여세요.)
- 카메라 영상은 보이지 않습니다. 폰이 영상을 보내지 않고 좌표만 보내기 때문입니다. 영상까지 보여 주려면 폰 화면 미러링을 같이 쓰세요.
- 서버 PC에서만 열립니다. 터널 주소로 `/view`를 열면 403이 나옵니다.
- 여기 색은 **서버가 판정에 쓰는** 왼손(파랑)·오른손(빨강)입니다. 좌우 점검을 이 화면으로 해도 됩니다.

## 5. 왼손·오른손 점검 (처음 한 번)

화면은 거울처럼 보이지만, 서버로는 반전하지 않은 원본 좌표를 보냅니다(학습 데이터와 같은 기준).
**내 오른손을 들었을 때 빨간색**, 왼손은 파란색으로 그려져야 정상입니다.
반대로 나오면 **좌우 바꾸기**를 누르세요. 선택은 그 폰에 저장됩니다.
좌우가 틀리면 양손 "아니", 한 손 단어의 손 판정이 틀어집니다.

## 주소 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `?mc=2` | 1 | MediaPipe 모델 크기. 학습 데이터는 2로 뽑았지만 폰에서는 느려서 기본 1. 최신 폰이면 2로 시험해 보세요 |
| `?fps=12` | 15 | 좌표를 보내는 최대 초당 횟수. 폰이 뜨거워지거나 느리면 낮추세요 (12fps에서도 구간 자르기 검증됨) |

예: `https://<주소>/?mc=2`

## 주의

- **MediaPipe 버전 차이**: 폰은 Holistic JS(`@mediapipe/holistic@0.5.1675471629`), 학습은 Python `mediapipe==0.10.21`입니다.
  같은 계열 모델이지만 좌표가 완전히 같지는 않아서, 웹캠 앱보다 인식률이 조금 낮을 수 있습니다.
- MediaPipe JS 파일은 jsDelivr CDN에서 받으므로 **폰에 인터넷이 연결돼 있어야** 합니다.
- 안내 영상은 `data/kr_temp/`(국립국어원 한국수어사전)에서 보냅니다. 저작권 때문에 이 서버를 공개 주소로 오래 열어 두지 마세요.

## 파일

```
tools/phone_demo/
├── server.py        FastAPI 서버: /, /view, /guide/{word}, WebSocket /ws·/ws/view, /static
├── test_server.py   가짜 파이프라인으로 메시지 변환·시계·WebSocket 흐름 테스트
└── static/
    ├── index.html   폰 화면 구성
    ├── style.css    앱과 같은 색 (tools/app/theme.py)
    ├── app.js       카메라, MediaPipe JS, 좌표 전송, 결과 표시
    ├── view.html    PC 관전 화면 (/view)
    ├── view.css
    └── view.js      서버가 받은 좌표·결과를 그려 보여 줌 (보기 전용)
```

테스트: `.venv\Scripts\python.exe -m unittest tools.phone_demo.test_server`

메시지 형식은 [server.py](server.py) 맨 위 설명을 보세요.
