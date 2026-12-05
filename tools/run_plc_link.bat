@echo off
rem Keyboard test of the PLC loop without the AI: O = good part, N = bad part, S = status, R = reset, Q = quit.
rem plc_link.py stays in the project root: the app imports it from there and its certs\ folder lives next to it.
cd /d "%~dp0.."
set /p PLCUSER=PLC user: 
set /p PLCPASS=PLC password: 
".venv\Scripts\python.exe" plc_link.py --user "%PLCUSER%" --password "%PLCPASS%" --secure
pause
