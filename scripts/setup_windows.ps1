# One-time setup on Windows 10/11 x64. Needs Python 3.11 (https://www.python.org/downloads/release/python-3118/).
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
$ErrorActionPreference = "Stop"
$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($py) { & py -3.11 -m venv .venv } else { & python -m venv .venv }
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -c "import sys; assert sys.version_info[:2]==(3,11), 'Python 3.11 is required, got '+sys.version"
& $vpy -m pip install --upgrade pip setuptools wheel
& $vpy -m pip install paddlepaddle==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
& $vpy -m pip install -r requirements.txt
& $vpy -m pip install -e . --no-deps
& $vpy -c "import paddle; assert not paddle.is_compiled_with_cuda(); print('paddle CPU OK', paddle.__version__)"
Write-Host "Setup done. Start with: powershell -File scripts\run_windows.ps1"
