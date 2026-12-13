@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "STREAMLIT_PYTHON="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1 && set "STREAMLIT_PYTHON=.venv\Scripts\python.exe"
)
if not defined STREAMLIT_PYTHON (
    set "STREAMLIT_PYTHON=python"
    if exist ".deps\streamlit\__init__.py" set "PYTHONPATH=%CD%\.deps;%PYTHONPATH%"
)

"%STREAMLIT_PYTHON%" -m streamlit run streamlit_app.py --global.developmentMode false --server.address 127.0.0.1 --browser.gatherUsageStats false %*
set "STREAMLIT_EXIT=%ERRORLEVEL%"
if not "%STREAMLIT_EXIT%"=="0" (
    echo See the error above. Install missing dependencies with python -m pip install -r requirements.txt.
    pause
)
popd
exit /b %STREAMLIT_EXIT%
