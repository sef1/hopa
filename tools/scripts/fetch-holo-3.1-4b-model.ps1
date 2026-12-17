<#
.SYNOPSIS
    Downloads the Holo3.1-4B Q4_K_M VLM weights used by the HOPA fallback backend.

.DESCRIPTION
    Fetches the two Holo3.1-4B files (Holo-3.1-4B-q4_k_m.gguf and
    Holo-3.1-4B-q8_0.mmproj) from the Mungert/Holo-3.1-4B-GGUF Hugging Face
    repository into integrations/androidworld/build/models/holo-3.1-4b/.

    Idempotent by default: a file that already exists at the expected size is
    skipped. Pass -Force to re-download, and -DryRun to print what would happen
    without downloading anything.

    The expected sizes below are the exact Hugging Face reported byte counts
    (3,589,885,984 bytes for the GGUF and 366,895,360 bytes for the mmproj). If
    a future upload changes the byte count, update the Size values in $files.

.PARAMETER DryRun
    Print the URL, target path and expected size of each file, then exit without
    downloading.

.PARAMETER Force
    Re-download files even when a target already exists at the expected size.

.EXAMPLE
    .\tools\scripts\fetch-holo-3.1-4b-model.ps1

.EXAMPLE
    .\tools\scripts\fetch-holo-3.1-4b-model.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [switch]$DryRun,

    [switch]$Force
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
# Skip the slow per-byte progress bar; this script prints its own progress.
$ProgressPreference = 'SilentlyContinue'

# Repo root is two levels above the script directory (tools/scripts).
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$targetDir = Join-Path $root 'integrations/androidworld/build/models/holo-3.1-4b'
$baseUrl = 'https://huggingface.co/Mungert/Holo-3.1-4B-GGUF/resolve/main'

# Name = remote filename, Size = exact expected byte count from Hugging Face.
$files = @(
    @{ Name = 'Holo-3.1-4B-q4_k_m.gguf'; Size = 3589885984L }
    @{ Name = 'Holo-3.1-4B-q8_0.mmproj';  Size = 366895360L }
)

function Format-Bytes([long]$Bytes) {
    if ($Bytes -ge 1000000000) { return ('{0:N2} GB' -f ($Bytes / 1000000000)) }
    if ($Bytes -ge 1000000) { return ('{0:N0} MB' -f ($Bytes / 1000000)) }
    return "$Bytes bytes"
}

foreach ($file in $files) {
    $url = "$baseUrl/$($file.Name)"
    $path = Join-Path $targetDir $file.Name

    if ($DryRun) {
        Write-Host ("url:   {0}" -f $url)
        Write-Host ("path:  {0}" -f $path)
        Write-Host ("size:  {0}" -f (Format-Bytes $file.Size))
        Write-Host ''
        continue
    }

    if ((Test-Path -LiteralPath $path) -and -not $Force) {
        $existing = (Get-Item -LiteralPath $path).Length
        if ($existing -eq $file.Size) {
            Write-Host ("skip:   {0} (already {1} bytes)" -f $file.Name, $existing)
            continue
        }
        Write-Host ("re-download: {0} (existing {1} bytes, expected {2})" -f `
            $file.Name, $existing, $file.Size)
    }

    if (-not (Test-Path -LiteralPath $targetDir)) {
        New-Item -ItemType Directory -Path $targetDir | Out-Null
    }

    Write-Host ("fetch:  {0}" -f $url)
    try {
        Invoke-WebRequest -Uri $url -OutFile $path
    } catch {
        Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        throw "Could not download $($file.Name): $($_.Exception.Message)"
    }

    $actual = (Get-Item -LiteralPath $path).Length
    if ($actual -ne $file.Size) {
        Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
        throw ("Size mismatch for {0}: downloaded {1} bytes, expected {2} bytes." -f `
            $file.Name, $actual, $file.Size)
    }
    Write-Host ("ok:     {0} ({1} bytes)" -f $file.Name, $actual)
}
