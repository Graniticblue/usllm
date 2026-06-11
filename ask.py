"""
ask.py
------
프로젝트 DB 자연어 질의응답 (SQL 우선 + 벡터 폴백 하이브리드).

흐름:
  질문 ─▶ [의도 감지]
          ├─ '비슷한/유사/추천' 의도  ─▶ 벡터 검색(유사 프로젝트 추천)
          └─ 그 외 ─▶ gemma4:31b 가 SQL 생성 ─▶ SQLite 실행
                        ├─ 결과 있음 ─▶ 답변
                        └─ 0건       ─▶ 벡터 폴백 ─▶ 답변

UI: rich (배너/패널/표/스피너/마크다운). 기본은 답변 위주, SQL/결과표는 명령어로.
사용법:  python ask.py   (먼저 python ingest_to_sqlite.py 로 DB 생성)
"""

import os
import re
import json
import sqlite3
import requests

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.live import Live
from rich.text import Text

# ===================== 설정 =====================
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "gemma4:31b"          # 빠른 테스트: "gemma4:latest" / "gemma2:2b"
EMBED_MODEL = "bge-m3"            # 벡터 폴백용 임베딩 모델
DB_PATH = "./project.db"
TABLE = "projects"
CHROMA_PATH = "./chroma_db"
CHROMA_COLLECTION = "projects"
MAX_SQL_RETRY = 3
MAX_ROWS_TO_LLM = 50
MAX_HISTORY = 6
LOWCARD_THRESHOLD = 40
VECTOR_TOP_K = 5
# ================================================

console = Console()

# "비슷한/유사/추천" 의도 → 벡터 검색으로 라우팅
RECOMMEND_RE = re.compile(r"(비슷|유사|닮은|추천|레퍼런스|참고할\s*만한|같은\s*느낌)")


# ----------------------------------------------------------------------------
# Ollama 호출
# ----------------------------------------------------------------------------
def llm_once(messages, label="생각하는 중"):
    """비스트리밍 호출 (SQL 생성용). rich 스피너 표시."""
    payload = {"model": LLM_MODEL, "messages": messages, "stream": False,
               "keep_alive": "30m", "options": {"temperature": 0}}
    with console.status(f"[cyan]{label}...", spinner="dots"):
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()["message"]["content"]


def llm_stream_markdown(messages, label="답변 생성 중"):
    """스트리밍 호출. 첫 토큰까지는 스피너, 이후 마크다운으로 라이브 렌더링."""
    payload = {"model": LLM_MODEL, "messages": messages, "stream": True,
               "keep_alive": "30m", "options": {"temperature": 0.3}}
    status = console.status(f"[cyan]{label}...", spinner="dots")
    status.start()
    live = None
    full = ""
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=600)
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            tok = chunk.get("message", {}).get("content", "")
            if tok:
                if live is None:
                    status.stop()
                    live = Live(console=console, refresh_per_second=8,
                                transient=True, vertical_overflow="visible")
                    live.start()
                full += tok
                live.update(Markdown(full))
            if chunk.get("done"):
                break
    finally:
        if live is not None:
            live.stop()
        else:
            status.stop()
    # 라이브 종료 후 최종본을 한 번 더 깔끔히 출력
    if full:
        console.print(Markdown(full))
    return full


def get_embedding(text):
    r = requests.post(f"{OLLAMA_URL}/api/embeddings",
                      json={"model": EMBED_MODEL, "prompt": text}, timeout=120)
    r.raise_for_status()
    return r.json()["embedding"]


# ----------------------------------------------------------------------------
# 벡터 검색 (폴백 / 유사 추천)
# ----------------------------------------------------------------------------
_chroma_collection = None
_chroma_tried = False


def get_chroma():
    """ChromaDB 컬렉션을 지연 로드. 없거나 비어있으면 None."""
    global _chroma_collection, _chroma_tried
    if _chroma_tried:
        return _chroma_collection
    _chroma_tried = True
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        col = client.get_collection(CHROMA_COLLECTION)
        if col.count() == 0:
            return None
        _chroma_collection = col
    except Exception:
        _chroma_collection = None
    return _chroma_collection


def vector_search(query, top_k=VECTOR_TOP_K):
    """질문을 임베딩해 유사 문서를 검색. (doc, meta, dist) 리스트 또는 None."""
    col = get_chroma()
    if col is None:
        return None
    with console.status("[cyan]의미 기반 검색 중...", spinner="dots"):
        emb = get_embedding(query)
        res = col.query(query_embeddings=[emb], n_results=top_k)
    return list(zip(res.get("documents", [[]])[0],
                    res.get("metadatas", [[]])[0],
                    res.get("distances", [[]])[0]))


# ----------------------------------------------------------------------------
# 스키마 introspection
# ----------------------------------------------------------------------------
def build_schema_text(conn):
    cur = conn.cursor()
    cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{TABLE}")').fetchall()]
    total = cur.execute(f'SELECT COUNT(*) FROM "{TABLE}"').fetchone()[0]
    lines = [f'테이블: "{TABLE}" (총 {total}행)', "컬럼:"]
    for c in cols:
        ndist = cur.execute(f'SELECT COUNT(DISTINCT "{c}") FROM "{TABLE}"').fetchone()[0]
        note = ""
        if 0 < ndist <= LOWCARD_THRESHOLD:
            vals = [str(r[0]) for r in cur.execute(
                f'SELECT DISTINCT "{c}" FROM "{TABLE}" WHERE "{c}" IS NOT NULL ORDER BY "{c}" LIMIT {LOWCARD_THRESHOLD}'
            ).fetchall()]
            note = "  값: " + ", ".join(vals)
        lines.append(f'  - "{c}"{note}')
    cur.execute(f'SELECT * FROM "{TABLE}" LIMIT 1')
    sample = cur.fetchone()
    if sample:
        lines.append("예시 행(첫 행):")
        for c, v in zip(cols, sample):
            lines.append(f'  "{c}" = {v!r}')
    return "\n".join(lines), total


SQL_SYSTEM_TMPL = """당신은 SQLite 전문가입니다. 사용자의 한국어 질문을 단 하나의 읽기 전용 SQL(SELECT)로 변환합니다.

규칙:
- 반드시 SELECT 문 하나만 출력. INSERT/UPDATE/DELETE/DROP 등 금지.
- 컬럼명은 반드시 큰따옴표로 감싼다. 예: "담당자(PM)"
- 날짜 컬럼은 'YYYY-MM-DD' 텍스트다. 기간(일수)은 julianday("끝날짜") - julianday("시작날짜") 로 계산한다.
- 부분 문자열은 LIKE '%키워드%' 를 쓴다.
- 숫자 비교가 필요하면 CAST("컬럼" AS REAL) 후 비교한다.
- 평균/합계/개수는 AVG/SUM/COUNT 를 쓴다.
- 이전 대화가 있으면 그 조건을 이어받는다.
- 설명 없이 아래 형식으로 SQL만 출력한다:
```sql
SELECT ...
```

[데이터베이스 스키마]
{schema}
"""

ANSWER_SYSTEM = (
    "당신은 프로젝트 데이터 분석 어시스턴트입니다. 주어진 [데이터]만 근거로 한국어로 "
    "간결하고 정확하게 답하세요. 데이터에 없으면 '데이터에서 찾을 수 없습니다'라고 하세요. "
    "여러 건이면 핵심을 표나 목록으로 정리하고, 숫자는 그대로 인용하세요."
)


def extract_sql(text):
    t = text
    if "```" in t:
        for p in t.split("```"):
            p = p.strip()
            if p.lower().startswith("sql"):
                p = p[3:].strip()
            if p.lower().lstrip().startswith(("select", "with")):
                return p.strip().rstrip(";").strip()
    low = t.lower()
    idx = low.find("select")
    if idx >= 0:
        return t[idx:].strip().rstrip("`").rstrip(";").strip()
    return t.strip().rstrip(";").strip()


FORBIDDEN = ("insert", "update", "delete", "drop", "alter", "create",
             "replace", "attach", "detach", "pragma", "vacuum")


def is_safe_select(sql):
    s = sql.strip().lower()
    if not (s.startswith("select") or s.startswith("with")):
        return False, "SELECT(또는 WITH) 문이 아닙니다."
    if ";" in sql.strip().rstrip(";"):
        return False, "여러 문장은 허용되지 않습니다."
    for kw in FORBIDDEN:
        if f" {kw} " in f" {s} " or s.startswith(kw + " "):
            return False, f"금지 키워드: {kw}"
    return True, ""


def run_sql(conn, sql):
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(MAX_ROWS_TO_LLM + 1)
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, rows
    except Exception as e:
        return None, str(e)


def rows_to_text(cols, rows):
    if not rows:
        return "(결과 없음)"
    trunc = len(rows) > MAX_ROWS_TO_LLM
    rows = rows[:MAX_ROWS_TO_LLM]
    lines = [" | ".join(cols)]
    for r in rows:
        lines.append(" | ".join("" if v is None else str(v) for v in r))
    txt = "\n".join(lines)
    if trunc:
        txt += f"\n... (상위 {MAX_ROWS_TO_LLM}행만)"
    return txt


def generate_sql(schema_text, history, question):
    """SQL 생성 + 에러 자동 교정. (sql, cols, rows) 또는 (None, None, err)."""
    messages = [{"role": "system", "content": SQL_SYSTEM_TMPL.format(schema=schema_text)}]
    for turn in history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": f"```sql\n{turn['sql']}\n```"})
    messages.append({"role": "user", "content": question})

    conn = sqlite3.connect(DB_PATH)
    last_err = None
    for attempt in range(1, MAX_SQL_RETRY + 1):
        raw = llm_once(messages, label=f"SQL 생성 중(시도 {attempt})")
        sql = extract_sql(raw)
        ok, why = is_safe_select(sql)
        if not ok:
            last_err = why
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"사용 불가({why}). 읽기 전용 SELECT 하나로 다시."}]
            continue
        cols, rows = run_sql(conn, sql)
        if cols is not None:
            conn.close()
            return sql, cols, rows
        last_err = rows
        messages += [{"role": "assistant", "content": f"```sql\n{sql}\n```"},
                     {"role": "user", "content": f"실행 오류:\n{last_err}\n고쳐서 올바른 SELECT 하나로 다시."}]
    conn.close()
    return None, None, last_err


def answer_from_sql(question, sql, cols, rows):
    user = (f"[질문]\n{question}\n\n[실행한 SQL]\n{sql}\n\n"
            f"[데이터: SQL 실행 결과]\n{rows_to_text(cols, rows)}\n\n위 결과로 답하세요.")
    return llm_stream_markdown([{"role": "system", "content": ANSWER_SYSTEM},
                                {"role": "user", "content": user}])


def answer_from_vector(question, results, recommend=False):
    ctx = "\n\n---\n\n".join(d for d, _m, _dist in results) if results else "(없음)"
    intent = ("사용자가 '유사한 프로젝트 추천'을 요청했습니다. 아래는 의미적으로 가장 가까운 프로젝트들입니다. "
              "추천 목록으로 정리해 제시하세요." if recommend else
              "정확히 일치하는 구조화 결과가 없어 의미 기반으로 가장 가까운 프로젝트를 찾았습니다.")
    user = f"[질문]\n{question}\n\n[안내]\n{intent}\n\n[데이터: 의미 검색 결과]\n{ctx}\n\n위 결과로 답하세요."
    return llm_stream_markdown([{"role": "system", "content": ANSWER_SYSTEM},
                                {"role": "user", "content": user}])


# ----------------------------------------------------------------------------
# UI 보조
# ----------------------------------------------------------------------------
def show_sql_panel(sql):
    if not sql:
        console.print("[dim](아직 생성된 SQL이 없습니다)[/]")
        return
    console.print(Panel(Syntax(sql, "sql", theme="monokai", word_wrap=True),
                        title="마지막 SQL", border_style="blue"))


def show_results_table(cols, rows):
    if not rows:
        console.print("[dim](표시할 결과가 없습니다)[/]")
        return
    table = Table(show_lines=False, header_style="bold cyan")
    show_cols = cols[:6]   # 너무 넓지 않게 앞 6개 컬럼만
    for c in show_cols:
        table.add_column(str(c), overflow="fold")
    for r in rows[:30]:
        table.add_row(*["" if v is None else str(v) for v in r[:6]])
    console.print(table)
    if len(cols) > 6:
        console.print(f"[dim]... 외 {len(cols)-6}개 컬럼 (전체는 'sql'로 쿼리 확인)[/]")


def footer(nrow, vector=False):
    mode = "의미검색" if vector else "SQL"
    more = " 이상" if nrow > MAX_ROWS_TO_LLM else ""
    console.print(f"[dim]🔎 {mode} · {nrow}건{more} 검색됨  ·  'sql' 쿼리 보기  ·  '상세' 결과표[/]")


# ----------------------------------------------------------------------------
def main():
    if not os.path.exists(DB_PATH):
        console.print(f"[red]오류:[/] {DB_PATH} 가 없습니다. 먼저 [bold]python ingest_to_sqlite.py[/] 실행.")
        return

    conn = sqlite3.connect(DB_PATH)
    schema_text, total = build_schema_text(conn)
    conn.close()

    vec_ready = get_chroma() is not None
    vec_txt = "[green]벡터 준비됨[/]" if vec_ready else "[yellow]벡터 인덱스 없음(폴백 비활성)[/]"
    console.print(Panel(
        Text.from_markup(
            f"[bold]📊 프로젝트 DB 질의응답[/]\n"
            f"모델 [cyan]{LLM_MODEL}[/]  ·  {total}건  ·  SQL+벡터 하이브리드  ·  {vec_txt}"),
        border_style="bright_magenta"))
    console.print("[dim]명령어:  질문 입력 → 답변   |   sql → 쿼리 보기   |   상세 → 결과표   |   clear → 이력 초기화   |   exit → 종료[/]")

    history = []
    last_sql = ""
    last_cols, last_rows = [], []
    last_vector = False

    while True:
        try:
            console.print()
            q = console.input("[bold bright_cyan]질문 ❯ [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]종료합니다.[/]")
            break
        if not q:
            continue
        low = q.lower()
        if low in ("exit", "quit", "q"):
            console.print("[dim]종료합니다.[/]")
            break
        if low == "clear":
            history.clear()
            console.print("[green]대화 이력을 초기화했습니다.[/]")
            continue
        if low == "sql":
            show_sql_panel(last_sql)
            continue
        if low in ("상세", "detail", "details"):
            show_results_table(last_cols, last_rows)
            continue

        try:
            # 1) '유사/추천' 의도 → 바로 벡터 검색
            if RECOMMEND_RE.search(q):
                results = vector_search(q)
                if results is None:
                    console.print("[yellow]벡터 인덱스가 아직 없습니다. python build_chromadb.py 로 만들어 주세요.[/]")
                    continue
                console.print("[dim]💡 의미 기반 유사 프로젝트 추천[/]")
                answer_from_vector(q, results, recommend=True)
                last_cols = ["프로젝트명", "코드", "거리"]
                last_rows = [(m.get("project_name"), m.get("code"), f"{d:.3f}")
                             for _doc, m, d in results]
                last_vector = True
                footer(len(results), vector=True)
                continue

            # 2) SQL 우선
            sql, cols, rows = generate_sql(schema_text, history, q)
            if sql is None:
                console.print(f"[red]SQL 생성 실패:[/] {rows}")
                continue
            last_sql = sql

            # 3) 0건 → 벡터 폴백
            if not rows:
                results = vector_search(q)
                if results:
                    console.print("[dim]💡 정확히 일치하는 결과가 없어 의미 기반으로 찾았어요[/]")
                    answer_from_vector(q, results, recommend=False)
                    last_cols = ["프로젝트명", "코드", "거리"]
                    last_rows = [(m.get("project_name"), m.get("code"), f"{d:.3f}")
                                 for _doc, m, d in results]
                    last_vector = True
                    footer(len(results), vector=True)
                    history.append({"question": q, "sql": sql})
                    if len(history) > MAX_HISTORY:
                        history.pop(0)
                    continue

            # 4) SQL 결과로 답변
            answer_from_sql(q, sql, cols, rows)
            last_cols, last_rows, last_vector = cols, rows, False
            footer(len(rows))
            history.append({"question": q, "sql": sql})
            if len(history) > MAX_HISTORY:
                history.pop(0)

        except requests.exceptions.ConnectionError:
            console.print("[red]Ollama 서버에 연결할 수 없습니다.[/]")
        except KeyboardInterrupt:
            console.print("\n[dim]중단됨[/]")


if __name__ == "__main__":
    main()
