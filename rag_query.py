"""
rag_query.py
------------
build_chromadb.py 로 만든 ChromaDB 인덱스를 사용하는 RAG 질의응답 CLI.
질문을 임베딩 -> ChromaDB에서 유사한 프로젝트 검색 -> 즉시 결과 표시.
AI 답변이 필요하면 '답변' 명령어로 요청합니다.

사용법:  python rag_query.py
"""

import sys
import json
import time
import threading
import requests

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import chromadb

# ===================== 설정 =====================
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "gemma4:31b"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "projects"
TOP_K = 5
MAX_HISTORY = 10
# ================================================

SYSTEM_PROMPT = (
    "당신은 주어진 프로젝트 데이터베이스를 참고해 답변하는 전문 어시스턴트입니다. "
    "반드시 제공된 [참고 데이터]에 있는 사실에만 근거해 답변하고, "
    "데이터에 없는 내용은 지어내지 말고 '제공된 데이터에서 찾을 수 없습니다'라고 답하세요. "
    "이전 대화 내용을 참고해 자연스럽게 이어서 답변하세요."
)

SPINNER_CHARS = ["|", "/", "-", "\\"]


def _run_spinner(stop_event: threading.Event):
    start = time.time()
    i = 0
    while not stop_event.is_set():
        elapsed = int(time.time() - start)
        sys.stdout.write(f"\r  {SPINNER_CHARS[i % 4]} 모델 응답 대기 중... ({elapsed}초)")
        sys.stdout.flush()
        time.sleep(0.15)
        i += 1
    sys.stdout.write("\r" + " " * 45 + "\r")
    sys.stdout.flush()


def get_embedding(text: str) -> list:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def retrieve(collection, query: str, top_k: int = TOP_K):
    q_emb = get_embedding(query)
    res = collection.query(query_embeddings=[q_emb], n_results=top_k)
    return list(zip(
        res.get("documents", [[]])[0],
        res.get("metadatas", [[]])[0],
        res.get("distances", [[]])[0],
    ))


def generate_answer(query: str, contexts: list, history: list) -> str:
    """검색된 문맥 + 대화 히스토리와 함께 gemma에 질의하고 스트리밍으로 출력합니다."""
    context_text = "\n\n---\n\n".join(c[0] for c in contexts) if contexts \
        else "관련 데이터를 찾을 수 없습니다."

    user_content = (
        f"[참고 데이터]\n{context_text}\n\n"
        f"[질문]\n{query}\n\n"
        f"[지침] 참고 데이터와 이전 대화를 바탕으로 간결하고 정확하게 한글로 답변하세요."
    )
    messages = list(history) + [{"role": "user", "content": user_content}]
    payload = {
        "model": LLM_MODEL,
        "system": SYSTEM_PROMPT,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",
    }

    full_response = ""
    resp = None
    stop_spinner = threading.Event()
    spinner = threading.Thread(target=_run_spinner, args=(stop_spinner,), daemon=True)
    spinner.start()
    got_first_token = False

    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=300)
        resp.raise_for_status()

        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            token = chunk.get("message", {}).get("content", "")

            if not got_first_token and token:
                stop_spinner.set()
                spinner.join()
                got_first_token = True

            sys.stdout.write(token)
            sys.stdout.flush()
            full_response += token

            if chunk.get("done", False):
                break

        print()
    except KeyboardInterrupt:
        stop_spinner.set()
        spinner.join()
        if resp:
            resp.raw.close()
        print("\n[!] 답변 생성이 중단되었습니다.")
        return full_response
    except Exception as e:
        stop_spinner.set()
        spinner.join()
        print(f"\n[오류] {e}")
    finally:
        stop_spinner.set()
        if resp:
            resp.raw.close()

    return full_response


def print_results_detail(results):
    """검색 결과를 프로젝트 상세 정보와 함께 표시합니다."""
    for idx, (doc, meta, dist) in enumerate(results, 1):
        print(f"\n  [{idx}] {meta.get('project_name', '?')}")
        print(f"      코드: {meta.get('code', '?')}  |  유사도: {1 - dist:.3f}")
        # 원본 문서에서 주요 필드 추출해 표시
        lines = doc.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # 프로젝트명과 코드는 이미 표시했으므로 건너뜀
            if line.startswith("프로젝트명:") or line.startswith("코드:"):
                continue
            print(f"      {line}")


def main():
    print("=" * 50)
    print("    ChromaDB 기반 프로젝트 검색 시스템")
    print("=" * 50)

    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        print(f"[오류] 컬렉션 '{COLLECTION_NAME}'을 찾을 수 없습니다.")
        print("       먼저  python build_chromadb.py  를 실행해 인덱스를 만드세요.")
        return

    print(f"[*] 인덱스 로드 완료 (저장된 벡터 {collection.count()}개)")
    print(f"[*] 상위 {TOP_K}개 결과 표시  |  AI 모델: {LLM_MODEL}")
    print()
    print("  명령어 안내:")
    print("    질문 입력    → 즉시 검색 결과 표시")
    print("    답변         → 마지막 검색 결과를 바탕으로 AI 답변 생성")
    print("    상세         → 마지막 검색 결과 상세 정보 보기")
    print("    clear        → 대화 히스토리 초기화")
    print("    exit         → 종료")

    history = []
    last_query = ""
    last_results = []

    while True:
        try:
            print("\n" + "-" * 50)
            query = input("질문 > ").strip()

            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                print("[*] 종료합니다.")
                break
            if query.lower() == "clear":
                history = []
                last_query = ""
                last_results = []
                print("[*] 대화 히스토리를 초기화했습니다.")
                continue

            # '답변' → 마지막 검색 결과 기반으로 AI 답변 생성
            if query.lower() in ["답변", "ai", "answer"]:
                if not last_results:
                    print("[!] 먼저 검색을 해주세요.")
                    continue
                print(f"[*] '{last_query}' 에 대해 AI 답변 생성 중...\n")
                answer = generate_answer(last_query, last_results, history)
                if answer.strip():
                    history.append({"role": "user", "content": last_query})
                    history.append({"role": "assistant", "content": answer})
                    if len(history) > MAX_HISTORY * 2:
                        history = history[2:]
                continue

            # '상세' → 마지막 검색 결과 상세 표시
            if query.lower() in ["상세", "detail", "details"]:
                if not last_results:
                    print("[!] 먼저 검색을 해주세요.")
                    continue
                print(f"[*] '{last_query}' 검색 결과 상세:")
                print_results_detail(last_results)
                continue

            # 일반 질문 → 즉시 검색 결과 표시
            print("[*] 검색 중...")
            results = retrieve(collection, query)
            last_query = query
            last_results = results

            print(f"[*] 검색 결과 {len(results)}건:")
            for idx, (doc, meta, dist) in enumerate(results, 1):
                print(f"    {idx}. {meta.get('project_name', '?')} "
                      f"(코드 {meta.get('code', '?')}, 유사도 {1 - dist:.3f})")

            print(f"\n    💡 '상세' → 상세정보  |  '답변' → AI가 분석")

        except KeyboardInterrupt:
            print("\n[*] 종료합니다.")
            break


if __name__ == "__main__":
    main()
