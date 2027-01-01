# Local AI Agent (`local-agent`)

맥북 M1 (8GB 통합 메모리) 및 **오프라인 Ollama** 환경에 맞춰 만든 확장형 터미널 AI 에이전트입니다. 외부 Python 패키지 없이 표준 라이브러리와 로컬 CLI 도구만으로 동작합니다.

## 실행 방법

```bash
# 기본 코딩 모드로 시작 (qwen3.5:4b, think=OFF, num_ctx=8192)
local-agent

# 역할 모드를 지정해서 시작 (code / general / med / study)
local-agent --mode med
local-agent --mode general

# 생각(Thinking) 모드를 켜고 깊은 추론 과정 보기
local-agent --think

# 특정 작업 폴더에서 단발성 실행
local-agent -d ~/my-project "이 프로젝트 구조 설명해줘"

# 오프라인 이미지 생성 백엔드 상태 확인
local-agent --check-image
```

## 지원 모드 (`/mode`)
- `code` (기본): 코드 탐색·수정·테스트·셸 자동화
- `general`: 파일, PDF/OCR 문서, 웹 검색, 노트, 이미지 생성 범용 어시스턴트
- `med`: 쿠바 의대 한국인 유학생 의학 교육·번역·학술 조교 (CUBA MED)
- `study`: 논문 정리·과제·요약·Obsidian/Anki 학습 조교

## 내장 도구 (`/tools`, 총 13개)
- **파일·코드**: `list_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `run_command`
- **문서·OCR**: `read_document` (`pdftotext` 우선 추출 후 스캔 PDF는 `apple-vision-ocr`, 이미지는 `tesseract` OCR)
- **웹 (온라인 시)**: `web_search` (DuckDuckGo HTML), `fetch_url` (웹페이지 본문 텍스트 추출)
- **학습 워크플로우**: `search_obsidian_notes`, `save_obsidian_note`, `create_anki_cards` (AnkiConnect 또는 `04_Anki_Staging/*.tsv` 폴백)
- **오프라인 이미지 생성**: `generate_image` (`stable-diffusion.cpp` CLI 또는 로컬 Draw Things / A1111 API 연동)

## 대화형 명령어
- `/help` : 도움말
- `/mode [이름]` : 모드 목록 확인 또는 전환 (`code`, `general`, `med`, `study`)
- `/tools` : 내장 도구 목록 확인
- `/image-setup` : 오프라인 이미지 생성 백엔드 상태 및 설정 방법 확인
- `/config [init]` : Vault/Anki/이미지 경로 설정 보기 (`init`으로 `~/.config/local-agent/config.json` 생성)
- `/models` : 설치된 로컬 모델 목록 확인
- `/model <이름>` : 모델 변경 (예: `/model qwen3.5:4b`)
- `/think` : Thinking 모드 ON/OFF 전환
- `/ctx <숫자>` : 컨텍스트 크기(`num_ctx`) 조정
- `/auto` : 파일 수정/명령/노트 저장 확인 프롬프트 생략 토글
- `/clear` : 대화 초기화
- `/exit` : 종료

## 오프라인 이미지 생성 설정 (M1 8GB)
Ollama 자체는 이미지 생성 기능이 없으므로 아래 두 가지 로컬 백엔드 중 하나를 연결해 사용합니다 (`generate_image` 실행 전 M1 8GB 메모리 확보를 위해 Ollama 모델을 자동 언로드합니다):

1. **Draw Things 앱 (가장 쉬움)**
   - Mac App Store에서 무료 `Draw Things` 설치 후 경량 모델(예: SD 1.5 / SDXL Turbo) 다운로드
   - Draw Things 설정에서 `HTTP API Server` 켜기 (`http://127.0.0.1:7860`)
2. **`stable-diffusion.cpp` CLI (`sd-cli`)**
   - `sd-cli` 설치 및 경량 `.gguf` / `.safetensors` 모델 준비
   - `/config init`으로 `~/.config/local-agent/config.json`을 생성한 뒤 `sd_bin`, `sd_model` 경로 입력 (또는 환경변수 `LOCAL_SD_BIN`, `LOCAL_SD_MODEL` 설정)

## M1 8GB 최적화 포인트
- **제한적 읽기 (`read_file`, `read_document`)**: 텍스트 150줄, PDF 한 번에 최대 10페이지로 제한해 컨텍스트 폭발 방지
- **자동 컨텍스트 압축**: 오래된 도구 출력 결과를 자동 축약해 대화 속도 유지
- **안전 승인**: 파일 쓰기·수정·명령 실행·노트 저장·Anki 추가·이미지 생성 전 확인 프롬프트(`[y/n/a]`) 제공

## 8GB RAM 운영 권장

- 기본값은 `num_ctx=8192`이지만, 8GB RAM 환경·40라운드 장기 세션에서는 `--ctx 4096` 또는 `/ctx 4096` 사용을 권장합니다.
- 환경 변수로 히스토리 예산을 조정할 수 있습니다: `LOCAL_AGENT_MAX_HISTORY=36`, `LOCAL_AGENT_MAX_HISTORY_CHARS=6000`.
