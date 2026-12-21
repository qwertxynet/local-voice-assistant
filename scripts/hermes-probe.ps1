# Probe: run one small Hermes task and record its real event stream (run on the 3520).
$dir = "C:\Users\spitd\claude\hermes-test"
New-Item -ItemType Directory -Force $dir | Out-Null
Set-Location $dir
$log = "C:\Users\spitd\claude\voice-assistant\docs\benchmarks\hermes-probe.jsonl"
$sw = [Diagnostics.Stopwatch]::StartNew()
& "$env:LOCALAPPDATA\hermes\bin\hermes.exe" chat --toolsets "terminal,file" --format stream-json `
    -q "Create hello.py in the current folder that prints 'hello from hermes', run it with python, and tell me exactly what it printed." `
    2> "$log.stderr.txt" | Tee-Object -FilePath $log
Write-Host ("probe exit {0} after {1:N0}s" -f $LASTEXITCODE, $sw.Elapsed.TotalSeconds)
