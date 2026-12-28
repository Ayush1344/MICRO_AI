@echo off
cd /d "%~dp0"

call "%~dp0Demo\Scripts\activate.bat"

set PYTHONUTF8=1

python "%~dp0LiveDemo.py"

pause
