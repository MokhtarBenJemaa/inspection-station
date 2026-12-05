@echo off
rem List the security policies and login types offered by the CODESYS OPC UA server (no login needed).
rem Runs from the project root, where .venv lives. Output: tools\endpoints_output.txt
cd /d "%~dp0.."
".venv\Scripts\python.exe" tools\endpoints.py > tools\endpoints_output.txt 2>&1
type tools\endpoints_output.txt
