@echo off
setlocal DisableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONSTARTUP="
set "__PYVENV_LAUNCHER__="
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "TCL_LIBRARY="
set "TK_LIBRARY="
set "TCLLIBPATH="
set "SCRIPT=%~dp0setup_studio.py"
set "RC=1"
set "CP="
for /f "tokens=2 delims=:" %%C in ('chcp') do set "CP=%%C"
chcp 65001 >nul
if not exist "%SCRIPT%" goto missing_source
if exist "%~dp0runtime\python312._pth" if exist "%~dp0runtime\python.exe" goto portable
for %%I in (py.exe) do set "LAUNCHER=%%~$PATH:I"
if not defined LAUNCHER goto fallback
"%LAUNCHER%" -0p 2>nul | "%SystemRoot%\System32\findstr.exe" /L /C:"3.12" >nul
if errorlevel 1 goto try310
"%LAUNCHER%" -3.12 -I -S -B -X utf8 "%SCRIPT%" %*
goto done

:try310
"%LAUNCHER%" -0p 2>nul | "%SystemRoot%\System32\findstr.exe" /L /C:"3.10" >nul
if errorlevel 1 goto fallback
"%LAUNCHER%" -3.10 -I -S -B -X utf8 "%SCRIPT%" %*
goto done

:fallback
for %%I in (python.exe) do set "INTERPRETER=%%~$PATH:I"
if not defined INTERPRETER goto missing_python
if /I not "%INTERPRETER:\Microsoft\WindowsApps\=%"=="%INTERPRETER%" goto missing_python
"%INTERPRETER%" -I -S -B -X utf8 "%SCRIPT%" %*
goto done

:portable
"%~dp0runtime\python.exe" -I -S -B -X utf8 "%SCRIPT%" %*
goto done

:missing_source
"%SystemRoot%\System32\findstr.exe" /B /L /C:"[GNM]" "%~f0"
goto finish

:missing_python
"%SystemRoot%\System32\findstr.exe" /B /L /C:"[Python]" "%~f0"
goto finish

:done
set "RC=%ERRORLEVEL%"

:finish
if "%~1"=="" pause
if defined CP chcp %CP% >nul
exit /b %RC%

[GNM] 未找到 setup_studio.py，请确认源码已完整解压。
[Python] 未发现已安装的 Python。请先安装 Windows x64 完整版 Python 3.12 或 3.10 并包含 Tcl/Tk。
[Python] 如果使用 Windows 离线整包，请直接双击 GNM-Studio.exe。
