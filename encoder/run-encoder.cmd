@echo off
setlocal EnableDelayedExpansion
rem Run the AAIMCOC encoder on this Windows machine: a folder of slides plus a labels file
rem become the node's data folder. Needs Docker Desktop (WSL2 backend) and, unless --no-gpu is
rem given, an NVIDIA GPU with the Windows driver installed. Re-running resumes; Ctrl-C stops
rem cleanly.
rem
rem   run-encoder.cmd            GPU
rem   run-encoder.cmd --no-gpu   slow CPU run, for tests and machines without a GPU
rem
rem Answers can be given up front through the environment: AAIMCOC_SLIDES, AAIMCOC_LABELS,
rem AAIMCOC_OUT, AAIMCOC_NODE, AAIMCOC_CASE_COL, AAIMCOC_SLIDE_COL, AAIMCOC_LABEL_COL, HF_TOKEN.

if not defined AAIMCOC_ENCODER_IMAGE set "AAIMCOC_ENCODER_IMAGE=ghcr.io/mdw-nl/aaimcoc-poc/aaimcoc-encoder@sha256:2ba429024b69ad0f475453e7d51c126d8a2b25480631c4d1a0a114e36afb6f3c"

set "USE_GPU=1"
if /I "%~1"=="--no-gpu" set "USE_GPU=0"
if /I "%~1"=="--help" goto :help
if /I "%~1"=="-h" goto :help

docker version >nul 2>&1
if errorlevel 1 (
  echo Docker is not running or not installed; start Docker Desktop and try again.
  exit /b 1
)

if not defined AAIMCOC_NODE set /p "AAIMCOC_NODE=Node name (the folder under %%USERPROFILE%%\vantage6) [aaimcoc-node]: "
if not defined AAIMCOC_NODE set "AAIMCOC_NODE=aaimcoc-node"
if not defined AAIMCOC_SLIDES set /p "AAIMCOC_SLIDES=Folder with the whole-slide images: "
if not defined AAIMCOC_LABELS set /p "AAIMCOC_LABELS=Labels file (CSV or semicolon-separated export): "
if not defined AAIMCOC_OUT set /p "AAIMCOC_OUT=Output folder [%USERPROFILE%\vantage6\%AAIMCOC_NODE%\data\aaimcoc]: "
if not defined AAIMCOC_OUT set "AAIMCOC_OUT=%USERPROFILE%\vantage6\%AAIMCOC_NODE%\data\aaimcoc"
if not defined AAIMCOC_CASE_COL set /p "AAIMCOC_CASE_COL=Column with the patient/case id [case_id]: "
if not defined AAIMCOC_CASE_COL set "AAIMCOC_CASE_COL=case_id"
if not defined AAIMCOC_SLIDE_COL set /p "AAIMCOC_SLIDE_COL=Column with the slide id (file name without extension) [slide_id]: "
if not defined AAIMCOC_SLIDE_COL set "AAIMCOC_SLIDE_COL=slide_id"
if not defined AAIMCOC_LABEL_COL set /p "AAIMCOC_LABEL_COL=Column with the label (HRP/HRD) [label]: "
if not defined AAIMCOC_LABEL_COL set "AAIMCOC_LABEL_COL=label"

set "AAIMCOC_SLIDES=%AAIMCOC_SLIDES:"=%"
set "AAIMCOC_LABELS=%AAIMCOC_LABELS:"=%"
set "AAIMCOC_OUT=%AAIMCOC_OUT:"=%"
if not exist "%AAIMCOC_SLIDES%\" (
  echo Slides folder not found: %AAIMCOC_SLIDES%
  exit /b 1
)
if not exist "%AAIMCOC_LABELS%" (
  echo Labels file not found: %AAIMCOC_LABELS%
  exit /b 1
)
if not exist "%AAIMCOC_OUT%\" mkdir "%AAIMCOC_OUT%"
for %%I in ("%AAIMCOC_SLIDES%") do set "SLIDES=%%~fI"
for %%I in ("%AAIMCOC_LABELS%") do set "LABELS=%%~fI"
for %%I in ("%AAIMCOC_OUT%") do set "OUT=%%~fI"
for %%I in ("%OUT%\..\..") do set "NODE_ROOT=%%~fI"
set "TOOL=%NODE_ROOT%\tools\aaimcoc-encoder"
if not exist "%TOOL%\weights\uni_v2\" mkdir "%TOOL%\weights\uni_v2"
if not exist "%TOOL%\log\" mkdir "%TOOL%\log"

if not defined HF_TOKEN if not exist "%TOOL%\weights\uni_v2\pytorch_model.bin" (
  echo The UNI2-h encoder weights are gated. Either paste a Hugging Face token of an account
  echo that was granted access to MahmoodLab/UNI2-h ^(used once, then cached^), or press Enter
  echo if you copied pytorch_model.bin into %TOOL%\weights\uni_v2\.
  set /p "HF_TOKEN=Hugging Face token (not shown after Enter): "
  cls
)

set "GPU_ARGS=--gpus all"
if "%USE_GPU%"=="0" set "GPU_ARGS=-e AAIMCOC_PREPARE_ALLOW_CPU=1"

set "PASS_ARGS="
for /f "delims== tokens=1" %%V in ('set AAIMCOC_PREPARE_ 2^>nul') do set "PASS_ARGS=!PASS_ARGS! -e %%V"

echo Running the encoder; progress is in %TOOL%\progress.json, logs in %TOOL%\log\
docker run --rm -it --init --name aaimcoc-encoder --hostname aaimcoc-encoder --shm-size 8g %GPU_ARGS% ^
  -e HF_TOKEN %PASS_ARGS% ^
  -e "AAIMCOC_PREPARE_CASE_COL=%AAIMCOC_CASE_COL%" ^
  -e "AAIMCOC_PREPARE_SLIDE_COL=%AAIMCOC_SLIDE_COL%" ^
  -e "AAIMCOC_PREPARE_LABEL_COL=%AAIMCOC_LABEL_COL%" ^
  -v "%SLIDES%:/slides:ro" ^
  -v "%LABELS%:/inputs/labels.csv:ro" ^
  -v "%OUT%:/out" ^
  -v "%TOOL%:/tool" ^
  -v v6-aaimcoc-job:/job ^
  -v v6-aaimcoc-hf-cache:/hf ^
  -v v6-aaimcoc-wsi-cache:/cache ^
  "%AAIMCOC_ENCODER_IMAGE%" prepare
exit /b %errorlevel%

:help
findstr /b /c:"rem " "%~f0"
exit /b 0
