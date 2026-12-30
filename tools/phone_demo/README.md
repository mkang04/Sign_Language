# 폰 시연 (C 방식)

휴대폰 브라우저에서 MediaPipe가 카메라 영상의 관절 좌표를 추출해 PC로 보내요. PC가 수어와 자세를 판정하고 결과를 휴대폰에 표시해요. 영상은 휴대폰에만 남고, 별도 앱 설치는 필요 없어요.

```text
폰 브라우저 (static/)                                      PC (server.py)
카메라 → MediaPipe Holistic JS → 관절 좌표 ── WebSocket /ws ──→ SignPipeline (앱과 같은 인식·판정)
                     화면에 결과 표시 ←────────── 결과 (상태, 안내 문구, 노란 선) ──┘
```

## 처음 설치할 때

Windows에 Python 3.12를 설치한 뒤 프로젝트 루트에서 PowerShell을 열고 실행하세요. 이미 설치한 항목은 건너뛰세요.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
winget install --id Cloudflare.cloudflared
```

## 설치 후 매번 실행할 때

프로젝트 루트에서 PowerShell 창 두 개를 열고 아래 두 방식 중 하나를 선택하세요.

### 1. Sign App에서 휴대폰을 카메라로 사용하기 (8001)

첫 번째 창에서 Sign App을 실행하면 휴대폰 연결 서버도 자동으로 시작돼요.

```powershell
.\.venv\Scripts\python.exe tools/app/sign_app.py --phone
```

두 번째 창에서 터널을 여세요.

```powershell
cloudflared tunnel --url http://127.0.0.1:8001
```

---

### 2. 휴대폰에서 웹 시연만 하기 (8000)

PC에서 Sign App 창을 띄우지 않고 휴대폰 화면만으로 수어 인식과 자세 안내를 보여 줄 때 사용해요. 예를 들어 시연자가 휴대폰에서 직접 연습을 시작하고 결과까지 확인할 때 이 방식을 선택하세요. PC에서는 웹 서버와 터널을 계속 실행해 두세요.

첫 번째 창에서 웹 서버를 실행하세요.

```powershell
.\.venv\Scripts\python.exe -m tools.phone_demo.server
```

두 번째 창에서 터널을 여세요.

```powershell
cloudflared tunnel --url http://127.0.0.1:8000
```

---

### 휴대폰 연결 및 종료 (공통)

두 번째 PowerShell 창에서 `cloudflared tunnel`을 실행한 직후 **출력 초반**을 보세요. `Your quick Tunnel has been created! Visit it at` 문구 바로 아래에 `https://…trycloudflare.com` 주소가 나와요. 로그가 많이 내려갔다면 위로 스크롤해 `trycloudflare.com`을 찾으세요.

그 줄의 HTTPS 주소 전체를 휴대폰 브라우저에서 열고 카메라 접근을 허용하세요. 터널을 다시 시작하면 새 주소가 나와요.

팀원마다 PC와 휴대폰이 한 대씩 있으면 각자 동시에 실행할 수 있어요. 각자 자기 PC에 표시된 주소를 사용하세요. 터널 하나에는 휴대폰 한 대만 연결할 수 있어요.

시연 중에는 두 창을 열어 두세요. 주소를 아는 사람은 누구나 접속할 수 있으니 끝나면 터널 창에서 Ctrl+C를 누르고 Sign App을 닫거나 웹 서버를 종료하세요.
