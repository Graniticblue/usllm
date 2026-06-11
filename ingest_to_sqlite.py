"""
ingest_to_sqlite.py
-------------------
폴더 내 모든 .jsonl 파일을 읽어 SQLite 표(projects)로 적재합니다.
- 모든 레코드의 키 합집합으로 컬럼을 자동 생성 (스키마 유동 대응)
- 날짜 문자열(2019-02-18T00:00:00)은 julianday 계산이 가능하도록 'YYYY-MM-DD'로 정규화
- 값은 원래 타입(정수/실수/문자열)을 보존해 저장 → 숫자 비교(레인수 >= 8)가 가능

사용법:  python ingest_to_sqlite.py
"""

import os
import re
import sys
import json
import glob
import sqlite3

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# ===================== 설정 =====================
DB_PATH = "./project.db"
TABLE = "projects"
# ================================================

# ISO 날짜/일시 패턴 (앞 10자리 YYYY-MM-DD 만 사용)
DATETIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ]\d{2}:\d{2}:\d{2}")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def normalize_value(v):
    """저장용으로 값을 정규화. 날짜형 문자열은 YYYY-MM-DD로 자르고, 그 외 타입은 보존."""
    if isinstance(v, str):
        m = DATETIME_RE.match(v)
        if m:
            return m.group(1)
        # 이미 YYYY-MM-DD 형태면 그대로
    return v


def load_records():
    """폴더 내 모든 .jsonl 에서 레코드(dict)와 컬럼 순서를 수집합니다."""
    records = []
    columns = []          # 첫 등장 순서 보존
    seen = set()
    files = glob.glob("*.jsonl")
    if not files:
        print("[!] 폴더에 .jsonl 파일이 없습니다.")
        return records, columns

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
                data["_source"] = filename
                for k in data.keys():
                    if k not in seen:
                        seen.add(k)
                        columns.append(k)
                records.append(data)
    return records, columns


def build_db(records, columns):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 타입명 없이 컬럼 생성 → BLOB(무변환) affinity. 값의 원래 타입을 그대로 보존.
    col_defs = ", ".join(f'"{c}"' for c in columns)
    cur.execute(f'CREATE TABLE "{TABLE}" ({col_defs})')

    placeholders = ", ".join("?" for _ in columns)
    insert_sql = f'INSERT INTO "{TABLE}" ({", ".join(chr(34)+c+chr(34) for c in columns)}) VALUES ({placeholders})'

    for rec in records:
        row = [normalize_value(rec.get(c)) for c in columns]
        cur.execute(insert_sql, row)

    conn.commit()
    return conn


def main():
    print("=" * 50)
    print("  JSONL -> SQLite 구조화 저장소 구축")
    print("=" * 50)

    records, columns = load_records()
    if not records:
        print("[!] 적재할 데이터가 없습니다. 종료합니다.")
        return

    conn = build_db(records, columns)
    cur = conn.cursor()
    count = cur.execute(f'SELECT COUNT(*) FROM "{TABLE}"').fetchone()[0]

    print(f"\n[완료] '{TABLE}' 테이블 생성 — {count}행 / {len(columns)}컬럼")
    print(f"       저장 위치: {os.path.abspath(DB_PATH)}")
    print(f"\n[스키마] 컬럼 목록:")
    for c in columns:
        print(f"   - {c}")

    # 적재 결과 미리보기 (날짜 정규화 확인용)
    print(f"\n[미리보기] 상위 3행 일부:")
    cur.execute(f'SELECT "코드", "프로젝트명", "발주처", "제출일", "심사일" FROM "{TABLE}" LIMIT 3')
    for r in cur.fetchall():
        print(f"   {r}")

    conn.close()
    print(f"\n이제  python ask.py  로 질문할 수 있습니다.")


if __name__ == "__main__":
    main()
