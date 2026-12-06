# Data

Place the FEM datasets here (not tracked by git). They are produced by
`dataset_generation/generateFEMDataset.m`:

```text
data/
    fine_mesh/                 lc = 2-6 mm
        fem_dataset.csv        one row of scalar results per case
        fields/
            case_000001/
            case_000002/
            ...
    medium_mesh/               lc = 6-12 mm
        fem_dataset.csv
        fields/
    coarse_mesh/               lc = 12-20 mm
        fem_dataset.csv
        fields/
```

`DATASET_ROOT` in `config.py` points to a `fields/` folder. The CSV files inside each case folder are described in the main README under "Dataset Format".
