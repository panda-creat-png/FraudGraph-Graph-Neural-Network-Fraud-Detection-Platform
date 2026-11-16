# FraudGraph Windows PowerShell Automation Script
param (
    [Parameter(Position=0)]
    [string]$Command = "help"
)

$VenvPython = ".\.venv\Scripts\python.exe"
$VenvPip = ".\.venv\Scripts\pip.exe"
$VenvUvicorn = ".\.venv\Scripts\uvicorn.exe"
$VenvStreamlit = ".\.venv\Scripts\streamlit.exe"
$VenvPytest = ".\.venv\Scripts\pytest.exe"

switch ($Command.ToLower()) {
    "setup" {
        Write-Host "Setting up Python virtual environment..." -ForegroundColor Cyan
        python -m venv .venv
        & $VenvPip install --upgrade pip
        & $VenvPip install -r requirements.txt
        & $VenvPip install -e .
        Write-Host "Setup complete!" -ForegroundColor Green
    }
    "data" {
        Write-Host "Generating synthetic transaction graph data..." -ForegroundColor Cyan
        & $VenvPython -c "from fraudgraph.data.loader import DataLoader; DataLoader().load_or_generate_synthetic(force_regenerate=True)"
        Write-Host "Data generation complete!" -ForegroundColor Green
    }
    "train" {
        Write-Host "Training Rule-Based, Tabular, and GraphSAGE GNN models..." -ForegroundColor Cyan
        & $VenvPython -m fraudgraph.models.pipeline
        Write-Host "Model training and evaluation complete!" -ForegroundColor Green
    }
    "api" {
        Write-Host "Launching FastAPI service at http://localhost:8000..." -ForegroundColor Cyan
        & $VenvUvicorn fraudgraph.api.main:app --host 127.0.0.1 --port 8000 --reload
    }
    "dashboard" {
        Write-Host "Launching Streamlit monitoring dashboard at http://localhost:8501..." -ForegroundColor Cyan
        & $VenvStreamlit run src/fraudgraph/dashboard/app.py --server.port 8501
    }
    "test" {
        Write-Host "Executing pytest suite..." -ForegroundColor Cyan
        & $VenvPytest
    }
    "docker-up" {
        Write-Host "Starting Docker Compose services..." -ForegroundColor Cyan
        docker compose up --build -d
    }
    "docker-down" {
        Write-Host "Stopping Docker Compose services..." -ForegroundColor Cyan
        docker compose down
    }
    default {
        Write-Host "FraudGraph Windows PowerShell Automation" -ForegroundColor Yellow
        Write-Host "Commands: setup, data, train, api, dashboard, test, docker-up, docker-down" -ForegroundColor White
        Write-Host "Example: .\run.ps1 test" -ForegroundColor Gray
    }
}
