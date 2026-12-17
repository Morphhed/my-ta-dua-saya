"""Gabungkan laporan hasil yang sudah selesai dari ketiga arsitektur."""
import argparse
import csv
import re
from pathlib import Path
from config import EXTERNAL_DRIVE

ARCHES = {
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EfficientNetB0",
}
SUFFIXES = {
    "frozen": "USULAN_SimCLR_CBAM_FT_A_Frozen",
    "partial": "USULAN_SimCLR_CBAM_FT_B_Partial",
    "full": "USULAN_SimCLR_CBAM_FT_C_Full",
    "baseline": "BASELINE_ImageNet_CBAM",
}
METRICS = {
    "Accuracy": "Accuracy",
    "Precision": "Precision (Weighted)",
    "Recall": "Recall (Weighted)",
    "F1": "F1-Score (Weighted)",
    "Sensitivity": "Sensitivity (Abnormal)",
    "Specificity": "Specificity (Normal)",
    "ROC-AUC": "ROC-AUC",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=SUFFIXES, default="full")
    parser.add_argument("--runs", type=Path, default=Path(EXTERNAL_DRIVE) / "runs_ta2")
    args = parser.parse_args()
    rows = []
    for arch, label in ARCHES.items():
        name = f"{label}_{SUFFIXES[args.strategy]}"
        path = args.runs / arch / "hasil_finetune_simclr" / f"Report_{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Report belum tersedia: {path}")
        text = path.read_text(encoding="utf-8")
        row = {"Backbone": label, "Strategy": args.strategy}
        for metric, label_text in METRICS.items():
            match = re.search(r"^" + re.escape(label_text) + r"\s*:\s*(\S+)", text, re.M)
            if not match:
                raise ValueError(f"Metrik {metric} tidak ditemukan: {path}")
            row[metric] = match.group(1)
        rows.append(row)
    out = args.runs / f"comparison_{args.strategy}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Disimpan: {out}")


if __name__ == "__main__":
    main()
