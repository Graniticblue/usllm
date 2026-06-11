@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=%~dp0venv\Scripts\python.exe

:menu
cls
echo ============================================
echo      Project DB Q^&A  (Text-to-SQL + Gemma)
echo ============================================
echo.
echo   [1] Ask questions        (ask.py)
echo   [2] Build SQLite DB      (ingest_to_sqlite.py)
echo   [3] Build vector index   (build_chromadb.py, optional)
echo   [4] Legacy vector chat   (rag_query.py)
echo   [0] Exit
echo.
echo   * After changing .jsonl data, run [2] to rebuild the DB.
echo.
set /p choice="Select number: "

if "%choice%"=="1" goto ask
if "%choice%"=="2" goto ingest
if "%choice%"=="3" goto vindex
if "%choice%"=="4" goto legacy
if "%choice%"=="0" exit /b
echo Invalid input.
pause
goto menu

:ask
cls
echo Starting Text-to-SQL Q^&A...  (type exit to quit)
echo.
"%PY%" ask.py
echo.
pause
goto menu

:ingest
cls
echo Building SQLite DB from .jsonl files...
echo.
"%PY%" ingest_to_sqlite.py
echo.
pause
goto menu

:vindex
cls
echo Building ChromaDB vector index (may be slow for large data)...
echo.
"%PY%" build_chromadb.py
echo.
pause
goto menu

:legacy
cls
echo Starting legacy vector RAG chat...  (type exit to quit)
echo.
"%PY%" rag_query.py
echo.
pause
goto menu