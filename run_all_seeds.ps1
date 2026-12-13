# run_all_seeds.ps1 -- 5-seed training for the detection models.
# Run from the (cheal_env) terminal, inside the Hybrid_Quantum_CT_Project folder.
# Safe to stop (Ctrl+C) and re-run: only runs that FINISHED are skipped.

$data = @("clean_data\processed_dataset")
$seeds = 0, 1, 2, 3, 4
$epochs = 25
$logDir = "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

foreach ($model in @("classical", "quantum")) {
    foreach ($seed in $seeds) {
        $done = Join-Path $logDir "${model}_seed${seed}.done"
        if (Test-Path $done) {
            Write-Host "[skip] $model seed $seed already finished" -ForegroundColor Yellow
            continue
        }
        $log = Join-Path $logDir "${model}_seed${seed}.log"
        Write-Host "`n=== Training $model, seed $seed ($(Get-Date -Format 'HH:mm')) ===" -ForegroundColor Green
        python -u train_detection.py --model $model --data $data --epochs $epochs --seed $seed --split_seed 42 --num_workers 0 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -eq 0) {
            New-Item -ItemType File -Force -Path $done | Out-Null
        } else {
            Write-Host "[error] $model seed $seed did not finish cleanly -- stopping." -ForegroundColor Red
            break
        }
    }
}

Write-Host "`nAll detection training complete. Next: evaluate_multiseed.py and type_classifier_confusion.py." -ForegroundColor Cyan