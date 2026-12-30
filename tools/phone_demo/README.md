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

> `cloudflared` 주소가 휴대폰에서 열리지 않거나 `429` 오류가 나면, 두 번째 창 대신 [VS Code로 휴대폰 연결하기](#vs-code로-휴대폰-연결하기-cloudflared-대신)를 따라 하세요.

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

---

## VS Code로 휴대폰 연결하기 (cloudflared 대신)

VS Code에 들어 있는 포트 전달 기능으로 휴대폰용 주소를 만들어요. `cloudflared` 없이 쓸 수 있고, GitHub 계정만 있으면 돼요. 캡처 속 주소는 예시예요.

### 1단계. Sign App 켜기

VS Code 터미널에서 실행하세요.

```powershell
.\.venv\Scripts\python.exe tools/app/sign_app.py --phone
```

앱의 카메라 자리에 `Waiting for your phone`이 보이면 다음 단계로 가세요. 앱은 계속 켜 두세요.

### 2단계. Ports 화면 열기

VS Code에서 `Ctrl+Shift+P`를 누르고 `Ports: Focus on Ports View`를 입력한 뒤 Enter를 누르세요.

<img src="images/vscode_1_ports_view.png" width="620" alt="명령 창에 Ports: Focus on Ports View를 입력한 화면">

### 3단계. 8001번 포트 전달하기

① **Forward a Port**를 누르고, ② `8001`을 입력한 뒤 Enter를 누르세요. GitHub 로그인 창이 뜨면 로그인하세요.

<img src="images/vscode_2_forward_port.png" width="620" alt="Forward a Port 버튼과 8001을 입력하는 칸">

### 4단계. Public으로 바꾸기

목록에 생긴 `8001`을 **마우스 오른쪽 버튼으로 클릭**하고 ① **Port Visibility** → ② **Public**을 고르세요.

<img src="images/vscode_3_public.png" width="620" alt="오른쪽 클릭 메뉴에서 Port Visibility, Public을 차례로 고르는 화면">

`You're about to create a publicly forwarded port`라는 확인 창이 뜨면 **Continue**를 누르세요.

### 5단계. 휴대폰에서 주소 열기

오른쪽 **Visibility**가 `Public`인지 확인하고, 주소에 마우스를 올려 ① **복사 버튼**을 누르세요.

<img src="images/vscode_4_address.png" width="850" alt="Forwarded Address 옆의 복사 버튼과 Public 표시">

1. 복사한 주소를 휴대폰으로 보내세요. (예: 카카오톡 나와의 채팅)
2. 휴대폰의 **Chrome**이나 **Safari** 주소창에 붙여 넣어 여세요. 카카오톡 안에서 바로 열면 카메라가 켜지지 않을 수 있어요.
3. 확인 화면이 나오면 **Continue**를 누르세요.
4. 카메라 접근을 **허용**하고 10~20초 기다리세요.

PC 앱에 내 몸이 **뼈대 선**으로 보이면 연결된 거예요. 영상은 PC로 보내지 않으니 실제 모습이 안 보여도 정상이에요.

<img src="images/app_connected.png" width="620" alt="연결된 뒤 Sign App의 카메라 자리에 뼈대 선이 보이는 화면">

### 끝내기

Ports 목록에서 `8001`을 오른쪽 클릭해 **Stop Forwarding Port**를 누르고 Sign App을 닫으세요. Public 주소는 아는 사람은 누구나 접속할 수 있으니 꼭 꺼 주세요.

### 안 될 때

| 보이는 화면 | 해결 방법 |
|---|---|
| 휴대폰: `Allow camera access and try again.` | 브라우저의 사이트 설정에서 카메라를 허용하고 새로고침하세요. |
| 휴대폰: `Another device connected. Reload to reconnect.` | 같은 주소를 연 다른 휴대폰이나 탭을 닫고 새로고침하세요. |
| 휴대폰: `Disconnected. Reconnecting…` | Sign App이 꺼졌는지 확인하세요. 다시 켜면 저절로 연결돼요. |
| PC: 연결됐다가 다시 `Waiting for your phone` | 휴대폰 화면이 꺼졌거나 다른 앱으로 넘어갔어요. 페이지로 돌아가 새로고침하세요. |

휴대폰에서 웹 시연만 할 때도 같은 방법을 쓸 수 있어요. 1단계에서 `.\.venv\Scripts\python.exe -m tools.phone_demo.server`를 실행하고, `8001` 대신 `8000`을 입력하세요.
