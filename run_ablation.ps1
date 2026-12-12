$ml = @("run", "-n", "geowind_ml", "--no-capture-output", "python")
$ph = @("run", "-n", "geowind2", "--no-capture-output", "python")
$variants = @(
    @{name = "full";  drop = "";    ntrain = 0},
    @{name = "nok";   drop = "k";   ntrain = 0},
    @{name = "nod";   drop = "D";   ntrain = 0},
    @{name = "onlyA"; drop = "k,D"; ntrain = 0},
    @{name = "n10";   drop = "";    ntrain = 10},
    @{name = "n25";   drop = "";    ntrain = 25},
    @{name = "n50";   drop = "";    ntrain = 50},
    @{name = "n100";  drop = "";    ntrain = 100}
)
foreach ($v in $variants) {
    foreach ($seed in 0, 1, 2) {
        $env:GW_DROP = $v.drop; $env:GW_NTRAIN = $v.ntrain; $env:GW_SUBSEED = $seed
        $tag = "abl-$($v.name)"
        & conda @ml train_cvae.py --data dataset_v1 --splits held_out real_test --n 20 --seed $seed --out "samples_${tag}_s$seed.csv"
        & conda @ph evaluate_designs.py --samples "samples_${tag}_s$seed.csv" --out "eval_${tag}_s$seed.csv"
        & conda @ph metrics.py --ref_dataset dataset_v1 reference_long --evaluated "eval_${tag}_s$seed.csv" --name $tag | Out-Null
    }
}
Remove-Item Env:GW_DROP, Env:GW_NTRAIN, Env:GW_SUBSEED