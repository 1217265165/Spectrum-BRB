param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path)
$ErrorActionPreference = 'Stop'
$rootPath = [IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
$prefix = $rootPath + [IO.Path]::DirectorySeparatorChar
function CheckedPath([string]$relative) {
    $path = [IO.Path]::GetFullPath((Join-Path $rootPath $relative))
    if (-not $path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $path" }
    return $path
}
function SharedHash([string]$path) {
    $stream = [IO.FileStream]::new($path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
    $hash = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($hash.ComputeHash($stream))).Replace('-','').ToLowerInvariant() }
    finally { $stream.Dispose(); $hash.Dispose() }
}
function SharedCopy([string]$source,[string]$target) {
    $input = [IO.FileStream]::new($source,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
    $output = [IO.FileStream]::new($target,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $input.CopyTo($output) } finally { $input.Dispose(); $output.Dispose() }
}
$plan = Get-Content -LiteralPath (CheckedPath 'docs/layout_plan.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$snapshot = CheckedPath 'archive/layout_20261229'
if ((Test-Path -LiteralPath $snapshot) -and (Get-ChildItem -LiteralPath $snapshot -Force)) { throw 'Layout migration has already started; inspect the manifest before resuming.' }
$allFiles = @()
foreach ($item in $plan.moves) {
    $source = CheckedPath $item[0]; $target = CheckedPath $item[1]
    if (-not (Test-Path -LiteralPath $source)) { throw "Missing source: $source" }
    if (Test-Path -LiteralPath $target) { throw "Destination exists: $target" }
    $allFiles += if (Test-Path -LiteralPath $source -PathType Container) {
        Get-ChildItem -LiteralPath $source -File -Recurse -Force
    } else { Get-Item -LiteralPath $source }
}
[IO.Directory]::CreateDirectory($snapshot) | Out-Null
$tracked = @(& git -C $rootPath -c core.quotepath=false ls-files)
$index = @{}
foreach ($relative in $tracked) { $index[$relative.Replace('\','/')] = $true }
$inventory = foreach ($file in ($allFiles | Sort-Object FullName -Unique)) {
    $relative = $file.FullName.Substring($prefix.Length).Replace('\','/')
    $matching = @($plan.moves | Where-Object { $relative -eq $_[0] -or $relative.StartsWith($_[0]+'/') } | Sort-Object { $_[0].Length } -Descending)[0]
    $destination = $matching[1] + $relative.Substring($matching[0].Length)
    [ordered]@{old=$relative;new=$destination;sha256=(SharedHash $file.FullName);bytes=$file.Length;tracked=[bool]$index[$relative]}
}
$inventory | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (CheckedPath 'outputs/layout_before.json') -Encoding utf8
# Preserve exact pre-migration text used by published hash records; data are moved, not copied.
$frozen = foreach ($relative in $tracked) {
    if ($relative -notmatch '^(src/|scripts/|tests/|docs/|results/|README.md|.github/)') { continue }
    if ([IO.Path]::GetExtension($relative) -notin @('.py','.md','.html','.ps1','.yml')) { continue }
    $source = CheckedPath $relative
    $target = CheckedPath ('archive/layout_20261229/frozen/'+$relative)
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
    Copy-Item -LiteralPath $source -Destination $target
    [ordered]@{logical_path=$relative;file=('archive/layout_20261229/frozen/'+$relative);sha256=(SharedHash $source)}
}
$frozen | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (CheckedPath 'archive/layout_20261229/frozen_manifest.json') -Encoding utf8
$retained = @()
foreach ($item in $plan.moves) {
    $source = CheckedPath $item[0]; $target = CheckedPath $item[1]
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
    try { Move-Item -LiteralPath $source -Destination $target }
    catch {
        if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw }
        [IO.Directory]::CreateDirectory($target) | Out-Null
        foreach ($file in (Get-ChildItem -LiteralPath $source -Recurse -File -Force)) {
            $relative = $file.FullName.Substring($source.Length).TrimStart([IO.Path]::DirectorySeparatorChar)
            $destination = [IO.Path]::GetFullPath((Join-Path $target $relative))
            if (-not $destination.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe fallback destination' }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
            try { Move-Item -LiteralPath $file.FullName -Destination $destination }
            catch {
                if (Test-Path -LiteralPath $destination) { throw }
                SharedCopy $file.FullName $destination
                $retained += [ordered]@{original=$file.FullName;copy=$destination;reason='Open document retained, not closed or deleted'}
            }
        }
        foreach ($directory in (Get-ChildItem -LiteralPath $source -Directory -Recurse -Force | Sort-Object FullName -Descending)) {
            if (-not (Get-ChildItem -LiteralPath $directory.FullName -Force)) { Remove-Item -LiteralPath $directory.FullName }
        }
        if (-not (Get-ChildItem -LiteralPath $source -Force)) { Remove-Item -LiteralPath $source }
    }
}
$verified = foreach ($entry in $inventory) {
    $path = CheckedPath $entry.new
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Lost file: $path" }
    if ((SharedHash $path) -ne $entry.sha256) { throw "Changed bytes: $path" }
    $entry
}
$public = @($verified | Where-Object { $_.tracked })
$public | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (CheckedPath 'docs/layout_file_manifest.json') -Encoding utf8
[IO.Directory]::CreateDirectory((CheckedPath 'outputs/archive/maintenance')) | Out-Null
Move-Item -LiteralPath (CheckedPath 'outputs/layout_before.json') -Destination (CheckedPath 'outputs/archive/maintenance/layout_before.json')
$retained | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (CheckedPath 'outputs/archive/maintenance/open_documents_retained.json') -Encoding utf8
[ordered]@{moved_files=$verified.Count;published_files=$public.Count;all_hashes_unchanged=$true;open_documents_retained=$retained.Count} | ConvertTo-Json
