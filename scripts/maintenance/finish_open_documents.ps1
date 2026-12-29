param([string]$Root = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$ErrorActionPreference = 'Stop'
$Root = [IO.Path]::GetFullPath($Root)
$prefix = $Root.TrimEnd('\') + '\'
function CheckedPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside workspace: $full"
    }
    return $full
}
$manifest = CheckedPath (Join-Path $Root 'outputs/archive/maintenance/open_documents_retained.json')
if (-not (Test-Path -LiteralPath $manifest)) { Write-Output 'No pending document manifest.'; exit 0 }
$rows = @(Get-Content -LiteralPath $manifest -Raw -Encoding utf8 | ConvertFrom-Json)
$pending = 0
foreach ($row in $rows) {
    $source = CheckedPath $row.original
    if (-not (Test-Path -LiteralPath $source)) { continue }
    $parent = CheckedPath (Split-Path -Parent $source)
    $folder = Split-Path -Leaf $parent
    $targetDir = CheckedPath (Join-Path $Root ("outputs/archive/open_originals/" + $folder))
    $target = CheckedPath (Join-Path $targetDir (Split-Path -Leaf $source))
    if (Test-Path -LiteralPath $target) {
        Write-Warning "Destination already exists; retained source: $source"
        $pending++; continue
    }
    try {
        $stream = [IO.File]::Open($source, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
        $stream.Dispose()
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        Move-Item -LiteralPath $source -Destination $target -ErrorAction Stop
        Write-Output "Archived original: $target"
        if (@(Get-ChildItem -LiteralPath $parent -Force).Count -eq 0) {
            Remove-Item -LiteralPath $parent
        }
    } catch {
        Write-Warning "Still open or unavailable; retained original: $source"
        $pending++
    }
}
Write-Output "Pending original documents: $pending"
