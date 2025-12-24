# setup_env.ps1
$ErrorActionPreference = "Stop"

Write-Host "Setting up Python 3.10 environment..."

# 1. Check if venv exists and remove it if so
if (Test-Path "venv") {
    Write-Host "Removing existing venv (this might take a moment)..."
    Remove-Item -Path "venv" -Recurse -Force
}

# 2. Create new venv using Python 3.10
Write-Host "Creating venv with Python 3.10..."
try {
    # Try using the detected py launcher with version flag
    py -3.10 -m venv venv
} catch {
    Write-Error "Failed to create venv with Python 3.10. Ensure 'py' launcher is installed and 3.10 is available."
    exit 1
}

$venvPython = ".\venv\Scripts\python.exe"

# 3. Install GDAL Wheel
$gdalWheel = "C:\Users\Terra\Downloads\GDAL-3.9.2-cp310-cp310-win_amd64.whl"
if (Test-Path $gdalWheel) {
    Write-Host "Installing GDAL from $gdalWheel..."
    & $venvPython -m pip install $gdalWheel
} else {
    Write-Warning "GDAL wheel not found at $gdalWheel. Please download it: https://github.com/cgohlke/geospatial-wheels/releases/download/v2024.9.22/GDAL-3.9.2-cp310-cp310-win_amd64.whl"
}

# 4. Install other requirements
Write-Host "Installing requirements..."
& $venvPython -m pip install --default-timeout=100 -r requirements.txt

Write-Host "----------------------------------------------------------------"
Write-Host "Setup complete!" 
Write-Host "To start the server, run the following two commands:"
Write-Host "1. .\venv\Scripts\activate"
Write-Host "2. python app.py"
Write-Host "----------------------------------------------------------------"
