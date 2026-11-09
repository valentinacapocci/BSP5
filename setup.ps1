$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Run-Python([string[]]$PythonArguments) {
    & .\.venv\Scripts\python.exe @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed. Read the error above; setup has stopped." }
}
if (!(Test-Path .venv\Scripts\python.exe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $PythonVersion = & python --version
        if ($PythonVersion -notmatch '^Python 3\.11\.') { throw 'Python 3.11 is required.' }
        python -m venv .venv
    } else { throw 'Python 3.11 was not found.' }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.11 environment.' }
}
Run-Python -PythonArguments @('-m','pip','install','--upgrade','pip')
# Compatible CPU pair; no NVIDIA GPU or CUDA download is required.
Run-Python -PythonArguments @('-m','pip','install','torch==2.11.0','torchaudio==2.11.0','--index-url','https://download.pytorch.org/whl/cpu')
Run-Python -PythonArguments @('-m','pip','install','-r','requirements.txt')
Run-Python -PythonArguments @('main.py','doctor')
Write-Host "Setup complete. Start with: .\.venv\Scripts\python.exe main.py"
