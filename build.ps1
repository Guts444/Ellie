param(
    [string]$Dotnet = "dotnet",
    [string]$Runtime = "win-x64",
    [string]$ModelDirectory = "$PSScriptRoot/models/multilingual-e5-small",
    [switch]$KeywordOnly
)
$ErrorActionPreference = 'Stop'
$folder = if ($KeywordOnly) { "dist-keyword" } else { "dist" }
$package = "$PSScriptRoot/$folder/ellie"
$publish = "$PSScriptRoot/artifacts/engine"
if (Test-Path $publish) { Remove-Item -Recurse -Force $publish }
if (Test-Path $package) { Remove-Item -Recurse -Force $package }
& $Dotnet publish "$PSScriptRoot/bridge/EllieBridge.csproj" -c Release -r $Runtime --self-contained true -o $publish
if ($LASTEXITCODE) { throw 'Publish failed' }
New-Item -ItemType Directory -Force "$package/engine" | Out-Null
Get-ChildItem $publish -File | Where-Object { $_.Extension -notin '.pdb','.lib' } | Copy-Item -Destination "$package/engine"
Copy-Item "$PSScriptRoot/ellie/*.py","$PSScriptRoot/ellie/plugin.yaml","$PSScriptRoot/LICENSE","$PSScriptRoot/THIRD_PARTY_NOTICES.md" -Destination $package
if (Test-Path "$PSScriptRoot/README.md") { Copy-Item "$PSScriptRoot/README.md" $package }
if (!$KeywordOnly) {
    $destination = "$package/engine/Models/multilingual-e5-small"
    New-Item -ItemType Directory -Force $destination | Out-Null
    foreach ($file in 'model.onnx','tokenizer.json','provenance.json') {
        Copy-Item "$ModelDirectory/$file" -Destination $destination
    }
}
foreach ($file in "EllieBridge.dll","EllieBridge.runtimeconfig.json") {
    if ((Get-FileHash "$package/engine/$file").Hash -ne (Get-FileHash "$publish/$file").Hash) {
        throw "Published file mismatch $file"
    }
}
Write-Output "Plugin folder $package"
