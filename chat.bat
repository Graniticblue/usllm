@echo off
chcp 65001 >nul
title Gemma Chat (Ollama)

:menu
cls
echo ============================================
echo            Gemma 대화하기 (Ollama)
echo ============================================
echo.
echo   [1] gemma2:2b      (가볍고 빠름, 1.6GB)
echo   [2] gemma4:latest  (크고 똑똑함, 9.6GB)
echo   [3] 설치된 모델 목록 보기
echo   [0] 종료
echo.
set /p choice="번호를 선택하세요: "

if "%choice%"=="1" goto run_gemma2
if "%choice%"=="2" goto run_gemma4
if "%choice%"=="3" goto list
if "%choice%"=="0" exit /b
echo 잘못된 입력입니다.
pause
goto menu

:run_gemma2
cls
echo gemma2:2b 와 대화를 시작합니다.  (종료: /bye)
echo.
ollama run gemma2:2b
goto menu

:run_gemma4
cls
echo gemma4:latest 와 대화를 시작합니다.  (종료: /bye)
echo.
ollama run gemma4:latest
goto menu

:list
cls
ollama list
echo.
pause
goto menu
