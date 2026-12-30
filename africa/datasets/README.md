# Africa Datasets

Real-world training datasets for Africa.

## Current datasets

| File | Description |
| :--- | :--- |
| `iris.csv` | Fisher Iris dataset — 150 samples, 4 sepal/petal measurements, `species` text-label column. |
| `iris_onehot.csv` | Iris with one-hot-encoded targets (`is_setosa,is_versicolor,is_virginica`) — ready for `load_csv`. |

## Using a dataset with `load_csv` (v0.2+)

```text
init Africa [4 -> 8 -> 3]
load_csv inputs, targets "africa/datasets/iris_onehot.csv" 4
```

Format rules: plain numeric CSV, one sample per row; the first *n* columns
are inputs, the remaining columns are targets. A header row is detected
and skipped automatically. Blank lines are ignored.

## Adding new datasets

- `.anaf` handles **numbers only**: numeric-encode categorical labels before
  adding a dataset (one-hot encoding for classification targets — see
  `iris_onehot.csv` as the reference).
- Small and redistributable: keep files under ~1 MB; no proprietary or
  personally identifiable data.
