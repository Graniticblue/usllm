import os
import sys
import json
import requests

# Windows 콘솔 UTF-8 출력 설정 (한글 깨짐 및 이모지 에러 방지)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

def load_jsonl_database():
    """폴더 내의 모든 .jsonl 파일을 읽어 검색용 데이터베이스를 구축합니다."""
    database = []
    
    # 현재 디렉토리 및 상위 디렉토리(있을 경우)에서 .jsonl 파일 검색
    files = [f for f in os.listdir(".") if f.endswith(".jsonl")]
    
    if not files:
        print("[!] 폴더 내에 .jsonl 파일이 존재하지 않습니다. sample_projects.jsonl 파일을 확인해 주세요.")
        return database

    print(f"[*] 데이터베이스 로드 중... (대상 파일: {', '.join(files)})")
    
    for filename in files:
        with open(filename, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    # 검색용 텍스트 (모든 키와 값을 결합하여 키워드 매칭에 사용)
                    search_words = []
                    text_parts = []
                    
                    for k, v in data.items():
                        if v is not None:
                            search_words.append(f"{k} {v}")
                            text_parts.append(f"- {k}: {v}")
                    
                    search_text = " ".join(search_words)
                    document_text = "\n".join(text_parts)
                    
                    # 프로젝트명과 코드 추출 (가중치 부여용)
                    project_name = data.get("프로젝트명", "") or data.get("project_name", "")
                    code = data.get("코드", "") or data.get("code", "")
                    
                    database.append({
                        "project_name": str(project_name),
                        "code": str(code),
                        "search_text": search_text,
                        "text": document_text
                    })
                except json.JSONDecodeError:
                    print(f"[경고] {filename} 파일의 {line_no}번째 라인이 올바른 JSON 형식이 아닙니다.")
                    
    print(f"[*] 총 {len(database)}개의 프로젝트 레코드를 로드했습니다.")
    return database

def retrieve_relevant_projects(query, database, top_k=2):
    """질문 키워드를 분석하여 가장 연관성이 높은 프로젝트 정보를 데이터베이스에서 추출합니다."""
    # 질문을 단어 단위로 쪼갬 (2글자 이상 단어 대상)
    query_words = [w.lower() for w in query.split() if len(w) >= 1]
    
    scored_results = []
    for doc in database:
        score = 0
        search_text = doc["search_text"].lower()
        
        for word in query_words:
            # 질문 내 단어가 문서에 포함될 때마다 점수 획득
            if word in search_text:
                score += 1
                # 프로젝트명이나 프로젝트 코드에 일치하면 가중치 2배 부여
                if word in doc["project_name"].lower() or word in doc["code"].lower():
                    score += 2
                    
        scored_results.append((score, doc["text"]))
        
    # 점수가 높은 순으로 정렬
    scored_results.sort(key=lambda x: x[0], reverse=True)
    
    # 매칭 점수가 0을 초과하는 유효한 결과만 필터링
    relevant = [text for score, text in scored_results if score > 0]
    return relevant[:top_k]

def query_gemma_with_context(query, contexts):
    """로컬 Ollama API를 호출하여 검색된 콘텍스트와 함께 질문에 답을 구합니다."""
    url = "http://localhost:11434/api/generate"
    
    # 검색된 컨텍스트를 프롬프트에 주입
    context_text = "\n\n---\n\n".join(contexts) if contexts else "관련 프로젝트 데이터를 데이터베이스에서 찾을 수 없습니다."
    
    system_prompt = (
        "당신은 주어진 프로젝트 데이터베이스(JSONL)를 참고하여 답변하는 전문 어시스턴트입니다.\n"
        "반드시 제공된 [참고 데이터]에 있는 사실에만 기반하여 질문에 명확하고 정직하게 답변해 주세요.\n"
        "참고 데이터에 없는 내용은 유추해서 지어내지 말고 '제공된 데이터에서 관련 정보를 찾을 수 없습니다'라고 말씀해 주세요."
    )
    
    user_prompt = (
        f"[참고 데이터]\n{context_text}\n\n"
        f"[질문]\n{query}\n\n"
        f"[지침]\n참고 데이터를 바탕으로 질문에 대해 간결하고 정확하게 한글로 답변해 주세요.\n\n"
        f"[답변]"
    )
    
    payload = {
        "model": "gemma2:2b",
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": True # 대답을 실시간으로 출력하기 위해 스트리밍 활성화
    }
    
    headers = {
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload), stream=True)
        response.raise_for_status()
        
        # 스트리밍 텍스트 실시간 출력
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line.decode("utf-8"))
                response_text = chunk.get("response", "")
                sys.stdout.write(response_text)
                sys.stdout.flush()
        print() # 마지막 줄바꿈
        
    except requests.exceptions.ConnectionError:
        print("\n[오류] Ollama 로컬 서버(localhost:11434)에 연결할 수 없습니다. 서비스가 구동 중인지 확인해 주세요.")
    except Exception as e:
        print(f"\n[오류] API 호출 중 문제가 발생했습니다: {e}")

def main():
    print("==================================================")
    print("    Gemma & JSONL 로컬 연동 질의응답 (RAG CLI)")
    print("==================================================")
    
    database = load_jsonl_database()
    if not database:
        print("[!] 데이터를 불러오지 못했습니다. 프로그램을 종료합니다.")
        return
        
    print("\n[!] 준비가 완료되었습니다. 질문을 입력해 주세요. (종료하시려면 'exit' 또는 'quit' 입력)")
    
    while True:
        try:
            print("\n--------------------------------------------------")
            query = input("질문 > ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                print("[*] 프로그램을 종료합니다. 감사합니다.")
                break
                
            # 1단계: 관련 정보 검색
            contexts = retrieve_relevant_projects(query, database)
            
            # 2단계: 로컬 Gemma에 참고 자료와 함께 질의
            print(f"[*] 검색된 관련 데이터 수: {len(contexts)}건")
            print("[*] 로컬 Gemma 답변 생성 중: ", end="")
            query_gemma_with_context(query, contexts)
            
        except KeyboardInterrupt:
            print("\n[*] 프로그램을 종료합니다.")
            break

if __name__ == "__main__":
    main()
