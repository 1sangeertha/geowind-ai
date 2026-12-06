$ml = @("run", "-n", "geowind_ml", "--no-capture-output", "python")
$ph = @("run", "-n", "geowind2", "--no-capture-output", "python")
foreach ($seed in 0, 1, 2) {
    & conda @ml train_cwgan.py --data dataset_v1 --seed $seed --out "samples_cwgan_s$seed.csv"
    & conda @ph evaluate_designs.py --samples "samples_cwgan_s$seed.csv" --out "eval_cwgan_s$seed.csv"
    & conda @ph metrics.py --ref_dataset dataset_v1 reference_long --evaluated "eval_cwgan_s$seed.csv" --name cwgan
}