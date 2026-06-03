param(
    [string]$HostName = "127.0.0.1",
    [int]$Port = 8787,
    [string]$ApiToken = "local-dev-token",
    [switch]$NoRestart,
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcRoot = Join-Path $ProjectRoot "src"
$DataRoot = Join-Path $ProjectRoot "data"
$EnvFile = Join-Path $ProjectRoot ".env"

function Stop-ExistingServer {
    param([string]$BindHost, [int]$BindPort)

    $pattern = "$BindHost`:$BindPort"
    $line = netstat -ano |
        Select-String $pattern |
        Select-String "LISTENING" |
        Select-Object -First 1

    if (-not $line) {
        return
    }

    $parts = ($line.ToString() -split "\s+") | Where-Object { $_ }
    $pidToStop = [int]$parts[-1]
    if ($pidToStop -gt 0) {
        Write-Host "Stopping existing server on $pattern (PID $pidToStop)..."
        Stop-Process -Id $pidToStop -Force
        Start-Sleep -Milliseconds 500
    }
}

if (-not $NoRestart) {
    Stop-ExistingServer -BindHost $HostName -BindPort $Port
}

$env:PYTHONPATH = $SrcRoot
$argsList = @(
    "-m", "search_agent.cli", "web",
    "--host", $HostName,
    "--port", "$Port",
    "--data-root", $DataRoot,
    "--env-file", $EnvFile,
    "--api-token", $ApiToken
)

Write-Host "Search Agent Web Console"
Write-Host "URL:   http://$HostName`:$Port/"
Write-Host "Token: $ApiToken"
Write-Host "Data:  $DataRoot"
Write-Host ""

if ($Foreground) {
    python @argsList
    exit $LASTEXITCODE
}

$command = "`$env:PYTHONPATH='$SrcRoot'; python $($argsList -join ' ')"
Start-Process `
    -FilePath powershell `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $command) `
    -WorkingDirectory $ProjectRoot `
    -WindowStyle Hidden

Start-Sleep -Seconds 2

$headers = @{ Authorization = "Bearer $ApiToken" }
try {
    $health = Invoke-RestMethod -Uri "http://$HostName`:$Port/api/health" -Headers $headers
    if ($health.ok) {
        Write-Host "Started successfully."
    } else {
        Write-Host "Started, but health check did not return ok=true."
    }
} catch {
    Write-Host "Server process was started, but health check failed:"
    Write-Host $_.Exception.Message
}

