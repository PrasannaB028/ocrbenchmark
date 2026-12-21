# Start the server + web UI on Windows. Open http://localhost:8000/ when it says "Workers warm".
#   powershell -File scripts\run_windows.ps1            (auto workers)
#   powershell -File scripts\run_windows.ps1 -Workers 4
param([int]$Workers = 0, [int]$Port = 8000)
& .\.venv\Scripts\python.exe -m invoice_ocr serve --port $Port --workers $Workers
