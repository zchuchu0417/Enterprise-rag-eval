# RAG 召回评测启动脚本
# 用法：
#   .\run.ps1                  # 跑 25 条基线
#   .\run.ps1 --compare        # 跑 A/B/C/D 消融 + 导出 CSV
#   .\run.ps1 --qid=Q25        # 只跑一条
#   .\run.ps1 --hard           # 换难例集
#   .\run.ps1 --rebuild        # 文档改了，强制重建索引

param([Parameter(ValueFromRemainingArguments = $true)]$Rest)

$root = $PSScriptRoot
$code = Join-Path $root 'code'

# ---- 1. 找可用的 Python（必须装了 psycopg）----
$candidates = @(
    'C:\Users\zhang\AppData\Local\Doubao\User Data\sandbox_runtime\bases\fa694f517e5995233c80a9a8db5212c2\python\python.exe',
    'C:\Users\zhang\anaconda3\python.exe'
)

$py = $null
foreach ($c in $candidates) {
    if (Test-Path -LiteralPath $c) {
        & $c -c "import psycopg" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) { $py = $c; break }
    }
}

if (-not $py) {
    Write-Host '[错误] 没找到装了 psycopg 的 Python。' -ForegroundColor Red
    Write-Host '请先在目标环境执行：python -m pip install "psycopg[binary]" numpy -i https://pypi.org/simple'
    exit 1
}

# ---- 2. 补环境变量 ----
if (-not $env:SILICONFLOW_API_KEY) {
    $env:SILICONFLOW_API_KEY = [Environment]::GetEnvironmentVariable('SILICONFLOW_API_KEY', 'User')
}
if (-not $env:SILICONFLOW_API_KEY) {
    Write-Host '[错误] 没有 SILICONFLOW_API_KEY 环境变量。' -ForegroundColor Red
    exit 1
}
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

# ---- 3. 确保数据库容器在跑 ----
$running = docker ps --filter 'name=rag-' --format '{{.Names}}' 2>&1
if ($running -notcontains 'rag-pg' -or $running -notcontains 'rag-es') {
    Write-Host '[启动] Docker 容器 rag-pg / rag-es ...' -ForegroundColor Yellow
    docker start rag-pg rag-es 2>&1 | Out-Null
    Start-Sleep -Seconds 20
}

# ---- 4. 跑评测 ----
Set-Location -LiteralPath $code
Write-Host "[解释器] $py" -ForegroundColor DarkGray
& $py run_eval.py @Rest
