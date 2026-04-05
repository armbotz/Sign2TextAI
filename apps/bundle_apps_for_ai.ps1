# PowerShell script to bundle git-tracked source files from the apps directory.
# Preserves folder structure and filters for source code files.

$ZIP_NAME = "apps_for_ai.zip"
$EXT_REGEXP = "\.(py|js|ts|tsx|jsx|html|css|yaml|yml|json|md|sql|sh|bat|proto|txt|env|xml|toml)$"
$STAGING_DIR = Join-Path $PSScriptRoot "temp_bundle_staging"

Write-Host "[1/3] Gathering git-tracked source files in apps/..." -ForegroundColor Cyan

# Find the repo root
$repoRoot = git rev-parse --show-toplevel
if (!$repoRoot) { 
    Write-Error "Not a git repository"
    exit 1 
}

# Change to repo root to get correct paths
Push-Location $repoRoot

# Get tracked files in apps/ and filter them
$files = git ls-files apps/ | Where-Object { 
    $_ -match $EXT_REGEXP -and $_ -notmatch 'package-lock|yarn.lock|pnpm-lock' 
}

if ($files) {
    # Clean and create staging directory
    if (Test-Path $STAGING_DIR) { Remove-Item $STAGING_DIR -Recurse -Force }
    New-Item -ItemType Directory -Path $STAGING_DIR | Out-Null

    # Copy files while preserving structure
    foreach ($f in $files) {
        $dest = Join-Path $STAGING_DIR $f
        $parent = Split-Path $dest -Parent
        if (!(Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        Copy-Item $f $dest -Force
    }

    Write-Host "[2/3] Zipping $($files.Count) files (preserving structure)..." -ForegroundColor Cyan
    
    # Zip the staged apps folder
    $zipPath = Join-Path $repoRoot "apps\$ZIP_NAME"
    $sourcePath = Join-Path $STAGING_DIR "apps\*"
    Compress-Archive -Path $sourcePath -DestinationPath $zipPath -Force

    # Clean up staging
    Remove-Item $STAGING_DIR -Recurse -Force
    
    Write-Host "[3/3] Done! Created apps\$ZIP_NAME" -ForegroundColor Green
} else {
    Write-Host "No matching source files found in apps/." -ForegroundColor Yellow
}

Pop-Location
