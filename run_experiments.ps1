# One-stop PowerShell runner for SpecWave-CBDNet experiments in VS Code.
# Usage:
#   .\run_experiments.ps1              # opens interactive menu
#   .\run_experiments.ps1 smoke        # verify models + real complexity benchmark
#   .\run_experiments.ps1 palsar       # train + eval PALSAR + cross-sensor Sentinel-1
#   .\run_experiments.ps1 sentinel     # train + eval Sentinel-1 + cross-sensor PALSAR
#   .\run_experiments.ps1 ablation     # run full progressive ablation on PALSAR
#   .\run_experiments.ps1 baselines    # run Table III baselines + SpecWave on Sentinel-1
#   .\run_experiments.ps1 figures      # generate curves, error overlays, failure cases
#   .\run_experiments.ps1 tb           # launch TensorBoard

param(
    [string]$Task = "",
    [int]$Epochs = 60,
    [int]$BatchSize = 8,
    [string]$Exp = "B7_SpecWave_CBDNet_Full",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Py = "C:\Users\Ananya\.venvs\cbdnet\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}

function Show-Menu {
    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "  SpecWave-CBDNet Experiment Runner" -ForegroundColor Cyan
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "  1. smoke      - Verify architectures & real CPU complexity"
    Write-Host "  2. palsar     - Train PALSAR + in-domain + PALSAR->Sentinel-1"
    Write-Host "  3. sentinel   - Train Sentinel-1 + in-domain + Sentinel-1->PALSAR"
    Write-Host "  4. ablation   - Full progressive ablation ladder (PALSAR)"
    Write-Host "  5. baselines  - Table III baselines + SpecWave (Sentinel-1)"
    Write-Host "  6. cross      - Bidirectional cross-dataset eval (trained ckpts)"
    Write-Host "  7. figures    - Generate training curves & failure galleries"
    Write-Host "  8. tb         - Launch TensorBoard on outputs/"
    Write-Host "==========================================================" -ForegroundColor Cyan
    $choice = Read-Host "Enter choice (name or 1-8)"
    switch ($choice) {
        "1" { return "smoke" }
        "2" { return "palsar" }
        "3" { return "sentinel" }
        "4" { return "ablation" }
        "5" { return "baselines" }
        "6" { return "cross" }
        "7" { return "figures" }
        "8" { return "tb" }
        default { return $choice }
    }
}

if (-not $Task) {
    $Task = Show-Menu
}

function Run-Checked {
    param([scriptblock]$Cmd)
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE. Stopping."
    }
}

switch ($Task.ToLower()) {
    "smoke" {
        Run-Checked { & $Py smoke_test.py }
    }
    "palsar" {
        Run-Checked { & $Py train.py --exp $Exp --data_dir datasets/train/palsar --tag palsar --epochs $Epochs --batch_size $BatchSize --seed $Seed --oil_pixel_value 255 }
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_palsar/best_model.pt" --test_dir datasets/test/palsar --val_dir datasets/train/palsar --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_palsar/best_model.pt" --test_dir datasets/test/sentinel --val_dir datasets/train/palsar --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
    }
    "sentinel" {
        Run-Checked { & $Py train.py --exp $Exp --data_dir datasets/train/sentinel --tag sentinel --epochs $Epochs --batch_size $BatchSize --seed $Seed --oil_pixel_value 255 }
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_sentinel/best_model.pt" --test_dir datasets/test/sentinel --val_dir datasets/train/sentinel --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_sentinel/best_model.pt" --test_dir datasets/test/palsar --val_dir datasets/train/sentinel --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
    }
    "cross" {
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_palsar/best_model.pt" --test_dir datasets/test/sentinel --val_dir datasets/train/palsar --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
        Run-Checked { & $Py test.py --exp $Exp --ckpt "outputs/${Exp}_sentinel/best_model.pt" --test_dir datasets/test/palsar --val_dir datasets/train/sentinel --oil_pixel_value 255 --tta --postproc --tune_threshold --save_preds }
    }
    "ablation" {
        Run-Checked { & $Py run_ablation.py --train_dir datasets/train/palsar --test_dir datasets/test/palsar --cross_test_dir datasets/test/sentinel --tag palsar --epochs $Epochs --batch_size $BatchSize --seed $Seed --oil_pixel_value 255 }
    }
    "baselines" {
        Run-Checked { & $Py run_ablation.py --train_dir datasets/train/sentinel --test_dir datasets/test/sentinel --cross_test_dir datasets/test/palsar `
            --experiments C_UNet C_DLinkNet34 C_DeepLabV3_R34 A0_Orig_CBDNet_DiceBCE_Adam B7_SpecWave_CBDNet_Full B8_SpecWave_CBDNet_CrossSensor `
            --tag sentinel --epochs $Epochs --batch_size $BatchSize --seed $Seed --oil_pixel_value 255 }
    }
    "figures" {
        if (Test-Path "outputs/${Exp}_palsar/history.json") {
            & $Py visualize.py --history "outputs/${Exp}_palsar/history.json" --out_png "figures/${Exp}_palsar_curves.png" --exp $Exp --ckpt "outputs/${Exp}_palsar/best_model.pt" --test_dir datasets/test/palsar --out_dir figures
        }
        if (Test-Path "outputs/${Exp}_sentinel/history.json") {
            & $Py visualize.py --history "outputs/${Exp}_sentinel/history.json" --out_png "figures/${Exp}_sentinel_curves.png" --exp $Exp --ckpt "outputs/${Exp}_sentinel/best_model.pt" --test_dir datasets/test/sentinel --out_dir figures
        }
    }
    "tb" {
        & "C:\Users\Ananya\.venvs\cbdnet\Scripts\tensorboard.exe" --logdir outputs
    }
    default {
        Write-Host "Unknown task: $Task" -ForegroundColor Red
        exit 1
    }
}
