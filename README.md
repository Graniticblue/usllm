# usllm — 로컬 프로젝트 DB 질의응답 (Text-to-SQL + 벡터 하이브리드)

JSONL 프로젝트 데이터를 **로컬 LLM(Ollama)** 으로 질의응답하는 시스템입니다.
클라우드 없이 전부 로컬에서 동작합니다.

- **SQL 경로**: 자연어 질문 → LLM이 SQL 생성 → SQLite 실행 → 결과를 자연어로 답변
  (필터·정렬·**평균/집계**·날짜 계산은 DB가 정확히 계산 → 환각 없음)
- **벡터 경로**: "비슷한/유사/추천" 의도이거나 SQL 결과가 0건이면 의미 기반 검색으로 폴백

## 구성

| 파일 | 역할 |
|------|------|
| `ingest_to_sqlite.py` | JSONL → SQLite(`project.db`) 적재 (날짜 정규화, 스키마 자동) |
| `build_chromadb.py` | JSONL → 벡터 인덱스(ChromaDB) 배치 임베딩 |
| `ask.py` | 메인 질의응답 CLI (rich UI, SQL 우선 + 벡터 폴백) |
| `rag_query.py` | (레거시) 순수 벡터 RAG CLI |
| `rag.bat` | 윈도우 런처 메뉴 |

## 사전 준비

1. [Ollama](https://ollama.com) 설치 후 모델 받기:
   ```bash
   ollama pull gemma4:31b     # 답변 생성용 LLM (가벼우면 gemma4:latest 등)
   ollama pull bge-m3         # 임베딩 모델 (한국어 우수)
   ```
2. 파이썬 패키지:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

## 사용법

1. 데이터 준비: `*.jsonl` 파일을 폴더에 둡니다. (한 줄 = 레코드 1개)
   예시는 `sample_projects.jsonl.example` 참고 — `sample_projects.jsonl` 로 복사하면 바로 테스트 가능.
2. 인덱스 빌드:
   ```bash
   python ingest_to_sqlite.py    # SQLite 구축
   python build_chromadb.py      # 벡터 인덱스 구축(선택, 벡터 경로용)
   ```
3. 질문:
   ```bash
   python ask.py
   ```
   또는 `rag.bat` (Windows 메뉴).

## 참고

- `.jsonl` 데이터 파일과 `project.db`, `chroma_db/`, `venv/` 는 `.gitignore` 로 제외됩니다.
  (실제 데이터는 저장소에 올리지 않습니다.)
- 모델명은 각 스크립트 상단 `LLM_MODEL` / `EMBED_MODEL` 에서 변경할 수 있습니다.
