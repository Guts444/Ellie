param([string]$Destination = (Join-Path $PSScriptRoot '..\models\multilingual-e5-small'))
$ErrorActionPreference='Stop'
$revision='614241f622f53c4eeff9890bdc4f31cfecc418b3'
$files=@(
    @{Remote='onnx/model_qint8_avx512_vnni.onnx';Local='model.onnx';Hash='dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88'},
    @{Remote='onnx/tokenizer.json';Local='tokenizer.json';Hash='0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39'}
)
New-Item -ItemType Directory -Path $Destination -Force | Out-Null
foreach($file in $files){
    $target=Join-Path $Destination $file.Local
    if((Test-Path -LiteralPath $target) -and (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant() -eq $file.Hash){continue}
    $temporary=$target+'.download'
    Invoke-WebRequest -Uri ('https://huggingface.co/intfloat/multilingual-e5-small/resolve/'+$revision+'/'+$file.Remote) -OutFile $temporary
    if((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant() -ne $file.Hash){throw 'Downloaded memory model checksum mismatch; the unverified file was not installed.'}
    Move-Item -LiteralPath $temporary -Destination $target -Force
}
@{model='intfloat/multilingual-e5-small';revision=$revision;license='MIT';files=$files} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $Destination 'provenance.json') -Encoding utf8
Write-Output 'Pinned local memory model and tokenizer verified.'
