@echo off
title DCI-QA Studio v2.0 Pro - Offline Radiotherapy PSQA Workstation
cd /d "%~dp0"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
echo ============================================================================
echo  DCI-QA Studio v2.0 Pro - Signed 2D/3D Gamma, Linear DCI ^& RTSTRUCT DVH
echo  100%% Local Offline Execution (http://127.0.0.1:8785) - Zero Cloud Upload
echo ============================================================================
echo  Keep this window open while using DCI-QA Studio in your browser.
echo  Press Ctrl+C to stop the local server.
echo ============================================================================
python -m dci_qa_studio.cli serve --host 127.0.0.1 --port 8785
pause
