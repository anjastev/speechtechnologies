param(
    [string]$Python = "python",
    [ValidateSet("today", "full")][string]$Profile = "today",
    [int]$Threads = 4
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& $Python -u "src/conference_validation/run.py" all --profile $Profile --threads $Threads
if ($LASTEXITCODE -ne 0) { throw "Stopped on error. Fix error, resume completed folds or continue frozen evaluation as appropriate." }
