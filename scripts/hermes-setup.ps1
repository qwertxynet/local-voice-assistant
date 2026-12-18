# Points Hermes Agent at the local 35B through Ollama (run on the 3520).
# The model alias qwen36-35b-hermes = the existing 35B with num_ctx 65536
# (Hermes requires >= 64k context). The original model is not changed.
$h = "$env:LOCALAPPDATA\hermes\bin\hermes.exe"
& $h config set model.default qwen36-35b-hermes
& $h config set model.provider custom
& $h config set model.base_url http://127.0.0.1:11434/v1
& $h config set model.context_length 65536
& $h --version
Write-Host "hermes-setup done"
