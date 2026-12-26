@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\anaconda3\envs\plant-disease-detection\python.exe"
if not exist "%PY%" (
  echo The plant-disease-detection Anaconda environment is missing.
  echo Follow README.md to install Python and requirements first.
  pause
  exit /b 1
)
"%PY%" -m streamlit run app.py
endlocal
