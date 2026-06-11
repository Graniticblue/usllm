"""
build_chromadb.py
-----------------
폴더 내 .jsonl 파일을 읽어 각 레코드를 로컬 임베딩 모델(Ollama)로 벡터화하고
ChromaDB(영구 저장소)에 저장합니다. 한 번 실행해 인덱스를 구축하는 용도입니다.

사용법:  python build_chromadb.py
"""

import os
import sys
import json
import glob
import requests

# Windows 콘솔 UTF-8 출력
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import chromadb

# ===================== 설정 =====================
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"                 # 로컬 임베딩 모델 (한국어 우수)
DB_PATH = "./chroma_db"                # ChromaDB 영구 저장 폴더
COLLECTION_NAME = "projects"
# ================================================


def get_embedding(text: str) -> list:
    """Ollama 임베딩 API로 텍스트 한 건을 벡터로 변환합니다."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def get_embeddings_batch(texts):
    """Ollama /api/embed 로 여러 텍스트를 한 번에 임베딩 (단건 대비 수십 배 빠름)."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def record_to_text(data: dict) -> str:
    """JSON 레코드를 임베딩하기 좋은 자연어 형태의 문자열로 변환합니다."""
    parts = []
    for k, v in data.items():
        if v is not None and str(v).strip() != "":
            parts.append(f"{k}: {v}")
    return "\n".join(parts)


def load_records():
    """폴더 내 모든 .jsonl 파일에서 레코드를 읽어옵니다."""
    records = []
    files = glob.glob("*.jsonl")
    if not files:
        print("[!] 폴더에 .jsonl 파일이 없습니다.")
        return records

    print(f"[*] 대상 파일: {', '.join(files)}")
    for filename in files:
        with open(filename, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[경고] {filename}:{line_no} JSON 형식 오류 — 건너뜁니다.")
                    continue

                code = str(data.get("코드") or data.get("code") or f"{filename}-{line_no}")
                name = str(data.get("프로젝트명") or data.get("project_name") or "")
                records.append({
                    "id": code,
                    "text": record_to_text(data),
                    "metadata": {
                        "source": filename,
                        "project_name": name,
                        "code": code,
                    },
                })
    return records


def check_ollama():
    """Ollama 서버와 임베딩 모델이 준비됐는지 확인합니다."""
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()
    except requests.exceptions.ConnectionError:
        print("[오류] Ollama 서버(localhost:11434)에 연결할 수 없습니다. Ollama가 실행 중인지 확인하세요.")
        sys.exit(1)

    models = [m["name"] for m in tags.get("models", [])]
    if not any(m.startswith(EMBED_MODEL) for m in models):
        print(f"[오류] 임베딩 모델 '{EMBED_MODEL}'이 없습니다. 먼저 실행하세요:  ollama pull {EMBED_MODEL}")
        sys.exit(1)


def main():
    print("=" * 50)
    print("  JSONL -> 로컬 임베딩 -> ChromaDB 인덱스 구축")
    print("=" * 50)

    check_ollama()

    records = load_records()
    if not records:
        print("[!] 인덱싱할 데이터가 없습니다. 종료합니다.")
        return
    print(f"[*] 총 {len(records)}개 레코드 로드 완료.")

    # ChromaDB 영구 저장소 준비
    # 기존 컬렉션이 있으면 이어서 진행(재개), 없으면 새로 생성
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        collection = client.get_collection(COLLECTION_NAME)
        already_done = collection.count()
        print(f"[*] 기존 컬렉션 발견 — 이미 {already_done}개 완료. 이어서 진행합니다.")
    except Exception:
        collection = client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        already_done = 0
        print("[*] 새 컬렉션 생성.")

    # 이미 저장된 ID 목록 조회 (재개 시 중복 방지)
    existing_ids = set()
    if already_done > 0:
        result = collection.get(include=[])
        existing_ids = set(result["ids"])

    # 미처리 항목만 배치로 임베딩 (단건 대비 수십 배 빠름)
    BATCH = 64
    pending = [r for r in records if r["id"] not in existing_ids]
    skipped = len(records) - len(pending)
    print(f"[*] '{EMBED_MODEL}' 배치 임베딩 — 대상 {len(pending)}개 (건너뜀 {skipped}개), 배치크기 {BATCH}")

    for start in range(0, len(pending), BATCH):
        chunk = pending[start:start + BATCH]
        try:
            embs = get_embeddings_batch([r["text"] for r in chunk])
        except Exception as e:
            print(f"    [{start + 1}~{start + len(chunk)}] [오류] {e}", flush=True)
            continue
        collection.upsert(
            ids=[r["id"] for r in chunk],
            embeddings=embs,
            documents=[r["text"] for r in chunk],
            metadatas=[r["metadata"] for r in chunk],
        )
        done = min(start + len(chunk), len(pending))
        print(f"    {done}/{len(pending)} 저장 (누적 {collection.count()})", flush=True)

    print("\n[완료] ChromaDB 인덱스 구축 성공!")
    print(f"       저장 위치: {os.path.abspath(DB_PATH)}")
    print(f"       컬렉션='{COLLECTION_NAME}', 저장된 벡터={collection.count()}개 (건너뜀={skipped}개)")
    print("\n이제  python rag_query.py  로 질문할 수 있습니다.")


if __name__ == "__main__":
    main()
