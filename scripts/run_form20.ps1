# Start the Form 20 web page: http://localhost:8020/   (the invoice server is separate, on port 8000)
#   powershell -File scripts\run_form20.ps1
# Read a whole folder into results\form20\batch\form20.csv:
#   powershell -File scripts\run_form20.ps1 -Folder "C:\path\to\forms"
# Benchmark a folder (speed, accuracy, all keys and values) into results\form20\benchmark\report.html:
#   powershell -File scripts\run_form20.ps1 -Folder "C:\path\to\forms" -Benchmark
param([string]$Folder = "", [int]$Port = 8020, [switch]$Benchmark)
$env:PYTHONPATH = "src"
if ($Folder -and $Benchmark) { & .\.venv\Scripts\python.exe -m form20_ocr benchmark $Folder }
elseif ($Folder) { & .\.venv\Scripts\python.exe -m form20_ocr batch $Folder }
else { & .\.venv\Scripts\python.exe -m form20_ocr serve --port $Port }
