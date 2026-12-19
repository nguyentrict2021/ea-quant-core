@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "REPO_URL=https://github.com/nguyentrict2021/ea-quant-core.git"
set "LOG_FILE=%~dp0git_push_log.txt"
set "TMP_OUT=%TEMP%\ea_git_last_out.txt"
set "FAIL_REASON="

echo ========================================================
echo   EA-QUANT-CORE - GIT COMMIT ^& PUSH (CO GHI LOG)
echo   Repo: %REPO_URL%
echo   Log : %LOG_FILE%
echo ========================================================
echo.

:: Ghi dau moc thoi gian vao log
>>"%LOG_FILE%" echo.
>>"%LOG_FILE%" echo ========================================================
>>"%LOG_FILE%" echo [%DATE% %TIME%] BAT DAU COMMIT ^& PUSH
>>"%LOG_FILE%" echo ========================================================

:: 1. Kiem tra dung thu muc ea-quant-core
if exist "pyproject.toml" goto :DIR_OK
if exist "ea-quant-core\pyproject.toml" (
    echo [INFO] Tu dong chuyen vao thu muc con ea-quant-core...
    cd /d "%~dp0ea-quant-core"
    goto :DIR_OK
)
set "FAIL_REASON=Khong tim thay pyproject.toml. Hay dat file .bat trong thu muc ea-quant-core."
goto :FAIL

:DIR_OK
:: 2. Kiem tra Git
where git >nul 2>nul
if errorlevel 1 (
    set "FAIL_REASON=May chua cai Git hoac Git chua co trong PATH."
    goto :FAIL
)

:: 3. Khoi tao hoac cap nhat remote
if not exist ".git" (
    echo [1/5] Khoi tao Git repository lan dau...
    git init >"%TMP_OUT%" 2>&1
    git branch -M main >>"%TMP_OUT%" 2>&1
    git remote add origin "%REPO_URL%" >>"%TMP_OUT%" 2>&1
) else (
    echo [1/5] Git repository da san sang.
    git remote set-url origin "%REPO_URL%" >nul 2>&1
    if errorlevel 1 git remote add origin "%REPO_URL%" >nul 2>&1
)

:: 4. Hien thi trang thai file
echo.
echo [2/5] Trang thai file hien tai:
git status -s
echo.

:: 5. Nhap commit message & tag (dung !bien! de khong bi crash khi co dau ngoac hay dau ^&)
set "DEFAULT_MSG=feat: update ea-quant-core"
set "COMMIT_MSG="
set /p "COMMIT_MSG=Nhap commit message (Enter de dung mac dinh): "
if "!COMMIT_MSG!"=="" set "COMMIT_MSG=!DEFAULT_MSG!"

set "TAG_VER="
set /p "TAG_VER=Nhap version tag (vd: v2.2.0, Enter de bo qua): "

>>"%LOG_FILE%" echo Commit Message: !COMMIT_MSG!
if not "!TAG_VER!"=="" >>"%LOG_FILE%" echo Version Tag   : !TAG_VER!

:: 6. Add & Commit
echo.
echo [3/5] Dang add ^& commit...
git add -A >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Loi khi chay git add -A."
    goto :FAIL_WITH_OUT
)

git diff --cached --quiet
if not errorlevel 1 (
    echo [INFO] Khong co file nao thay doi so voi commit truoc. Chuyen sang buoc push...
    >>"%LOG_FILE%" echo [INFO] Khong co thay doi moi de commit.
    goto :DO_PUSH
)

git commit -m "!COMMIT_MSG!" >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Loi khi chay git commit (kiem tra user.name/user.email hoac xung dot file)."
    goto :FAIL_WITH_OUT
)
type "%TMP_OUT%"
type "%TMP_OUT%" >>"%LOG_FILE%"

:DO_PUSH
:: 7. Push len origin main
echo.
echo [4/5] Dang push len origin main...
git push -u origin main >"%TMP_OUT%" 2>&1
if not errorlevel 1 (
    type "%TMP_OUT%"
    type "%TMP_OUT%" >>"%LOG_FILE%"
    goto :DO_TAG
)

echo.
echo [CANH BAO] Push lan 1 that bai. Chi tiet loi:
type "%TMP_OUT%"
type "%TMP_OUT%" >>"%LOG_FILE%"
echo.
set "DO_PULL="
set /p "DO_PULL=Ban co muon pull --rebase tu GitHub roi push lai khong? (y/n): "
if /i not "!DO_PULL!"=="y" (
    set "FAIL_REASON=Push bi tu choi va nguoi dung chon khong pull --rebase."
    goto :FAIL
)

git pull origin main --rebase --allow-unrelated-histories >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Loi khi pull --rebase (co the bi conflict file, can xu ly thu cong)."
    goto :FAIL_WITH_OUT
)
type "%TMP_OUT%"
type "%TMP_OUT%" >>"%LOG_FILE%"

git push -u origin main >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Push lan 2 van that bai (kiem tra quyen dang nhap GitHub hoac mang)."
    goto :FAIL_WITH_OUT
)
type "%TMP_OUT%"
type "%TMP_OUT%" >>"%LOG_FILE%"

:DO_TAG
:: 8. Tao & push tag neu co nhap
if "!TAG_VER!"=="" (
    echo.
    echo [5/5] Bo qua tao tag.
    goto :SUCCESS
)

echo.
echo [5/5] Dang tao va push tag !TAG_VER!...
git tag -f "!TAG_VER!" >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Loi khi tao tag !TAG_VER!."
    goto :FAIL_WITH_OUT
)
git push origin "!TAG_VER!" --force >"%TMP_OUT%" 2>&1
if errorlevel 1 (
    set "FAIL_REASON=Push code thanh cong nhung loi khi push tag !TAG_VER!."
    goto :FAIL_WITH_OUT
)
type "%TMP_OUT%"
type "%TMP_OUT%" >>"%LOG_FILE%"

:SUCCESS
echo.
echo ========================================================
echo   [THANH CONG] Da commit ^& push len GitHub!
echo   Xem log chi tiet tai: %LOG_FILE%
echo   GitHub Actions: https://github.com/nguyentrict2021/ea-quant-core/actions
echo ========================================================
>>"%LOG_FILE%" echo [KET QUA] THANH CONG
goto :END

:FAIL_WITH_OUT
echo.
echo --- CHI TIET LOI TU GIT ---
type "%TMP_OUT%"
echo ---------------------------
>>"%LOG_FILE%" echo --- CHI TIET LOI TU GIT ---
type "%TMP_OUT%" >>"%LOG_FILE%"
>>"%LOG_FILE%" echo ---------------------------

:FAIL
echo.
echo ========================================================
echo   [THAT BAI] Ly do: !FAIL_REASON!
echo   Chi tiet da duoc luu vao: %LOG_FILE%
echo ========================================================
>>"%LOG_FILE%" echo [KET QUA] THAT BAI - Ly do: !FAIL_REASON!

:END
if exist "%TMP_OUT%" del /q "%TMP_OUT%" >nul 2>&1
echo.
pause
exit /b 0
