param([string]$Python="python",[int]$Threads=4)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
& $Python -u "src/final_optimization/run.py" all --threads $Threads
if ($LASTEXITCODE -ne 0) { throw "Stopped on error. Fix error and resume appropriate phase." }
