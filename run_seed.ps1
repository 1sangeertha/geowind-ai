param([int]$seed = 0, [string]$data = "dataset_v1")
$ml = @("run", "-n", "geowind_ml", "--no-capture-output", "python")
$ph = @("run", "-n", "geowind2", "--no-capture-output", "python")
$splits = @("--splits", "held_out", "real_test")

Write-Host "== training and sampling (seed $seed) =="
& conda @ml train_flow.py --data $data --hidden 64 --transforms 3 --epochs 400 --seed $seed --out "flow_s$seed.pt"
& conda @ml sample_flow.py --ckpt "flow_s$seed.pt" --data $data @splits --n 40 --seed $seed --out "samples_flow_s$seed.csv"
& conda @ml train_cvae.py --data $data @splits --n 40 --seed $seed --out "samples_cvae_s$seed.csv"
& conda @ml train_cgauss.py --data $data @splits --n 40 --seed $seed --out "samples_cgauss_s$seed.csv"
& conda @ml sample_random.py --data $data @splits --n 40 --seed $seed --out "samples_random_s$seed.csv"

Write-Host "== physics evaluation =="
foreach ($m in "flow", "cvae", "cgauss", "random") {
    & conda @ph evaluate_designs.py --samples "samples_${m}_s$seed.csv" --out "eval_${m}_s$seed.csv"
}

Write-Host "== metrics =="
foreach ($m in "flow", "cvae", "cgauss", "random") {
    & conda @ph metrics.py --ref_dataset $data reference_long --evaluated "eval_${m}_s$seed.csv" --name $m
}