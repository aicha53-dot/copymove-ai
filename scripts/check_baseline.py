"""Reconcile historical CSVs with the manifest without executing notebooks."""
from pathlib import Path
import json
import math
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]


def check():
    manifest = pd.read_csv(ROOT / "data/processed/manifest.csv")
    cfg = json.loads((ROOT / "data/processed/preprocessing.json").read_text())
    train = manifest[(manifest.split == "train") & manifest.variant.isin(cfg["train_variants"])]
    val = manifest[(manifest.split == "val") & manifest.variant.isin(cfg["val_variants"])]
    test = manifest[manifest.split == "test"]
    frames = dict(internal=test[test.variant == "BASE"], robustness=test[test.variant != "BASE"],
                  external=manifest[manifest.split == "external"])
    counts = [len(manifest), len(train), len(val), len(test), *map(len, frames.values())]
    if counts != [10166, 2198, 36, 1200, 48, 1152, 182]:
        raise ValueError(counts)
    results = ROOT / "results"
    comparison = pd.read_csv(results / "comparison_unet_sift.csv")
    records = {}
    for prefix, model in [("", "U-Net RGB"), ("sift_", "SIFT + RANSAC")]:
        table = pd.read_csv(results / (prefix + "final_metrics.csv"), index_col=0)
        for split, expected in frames.items():
            name = prefix + "predictions_" + split + ".csv"
            df = pd.read_csv(results / name)
            fields = ["image", "label", "group", "scene", "split", "variant", "sha256"]
            pd.testing.assert_frame_equal(df[fields].sort_values("image").reset_index(drop=True),
                                          expected[fields].sort_values("image").reset_index(drop=True))
            positives = df[df.label == 1]
            values = dict(n=len(df), accuracy=accuracy_score(df.label, df.pred),
                          f1=f1_score(df.label, df.pred))
            for metric in ["dice", "iou"]:
                if split == "external":
                    if df[metric].notna().any():
                        raise ValueError("Unexpected external pixel score")
                    values[metric] = None
                else:
                    if positives[metric].isna().any():
                        raise ValueError("Incomplete pixel metrics")
                    values[metric] = positives[metric].mean()
            row = comparison[(comparison.modele == model) & (comparison.dataset == split)].iloc[0]
            for key, value in values.items():
                for reported in [row[key], table.loc[split, key]]:
                    if not (pd.isna(reported) if value is None else
                            math.isclose(reported, value, rel_tol=0, abs_tol=1e-12)):
                        raise ValueError((name, key, reported, value))
            records[name] = dict(**values, positives=len(positives))
    return dict(train=len(train), validation=len(val), test=len(test), predictions=records)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
