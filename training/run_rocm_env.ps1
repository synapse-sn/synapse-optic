<#
.SYNOPSIS
Synapse SNN-OCR Zero-ONNX 통합 GPU 자동 인식(NVIDIA CUDA / AMD ROCm HIP / CPU 폴백) 학습 실행기
설치된 Python 환경 중 GPU(CUDA 또는 ROCm) 가속이 활성화된 인터프리터를 자동 선택하여 학습을 실행합니다.
#>

param(
    [Parameter(Mandatory = $true)][string]$ScriptPath,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ScriptArgs
)

$ErrorActionPreference = 'Stop'
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
$env:PYTHONUTF8 = '1'

$CandidatePaths = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)

$CmdPy = Get-Command python -ErrorAction SilentlyContinue
if ($null -ne $CmdPy -and $CandidatePaths -notcontains $CmdPy.Source) {
    $CandidatePaths += $CmdPy.Source
}

$SelectedPython = $null
foreach ($Py in $CandidatePaths) {
    if (-not (Test-Path -LiteralPath $Py)) { continue }
    try {
        $Check = & $Py -c "import torch; print('GPU' if torch.cuda.is_available() else 'CPU')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $Check -match 'GPU') {
            $SelectedPython = $Py
            break
        }
        if ($null -eq $SelectedPython -and $LASTEXITCODE -eq 0) {
            $SelectedPython = $Py
        }
    } catch {
        continue
    }
}

if ($null -eq $SelectedPython) {
    throw "실행 가능한 Python(PyTorch) 인터프리터를 찾을 수 없습니다."
}

& $SelectedPython $ScriptPath @ScriptArgs
exit $LASTEXITCODE
