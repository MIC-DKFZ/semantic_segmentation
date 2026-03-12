import json
from pathlib import Path
from typing import Any

import pandas as pd
from vidata.io import load_yaml


def convert_value(s: str, cast_bools: bool = True) -> Any:
    """Return s as bool/int/float when it looks like one, else as string."""
    s = s.strip()
    if cast_bools:
        low = s.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    # Try integer first (so "3" -> 3 instead of 3.0)
    try:
        # Only treat as int if it's actually an integer-looking string
        if s and (s.isdigit() or (s[0] in "+-" and s[1:].isdigit())):
            return int(s)
    except ValueError:
        pass
    # Then try float (handles 0.1, .5, 1e-3, etc.)
    try:
        return float(s)
    except ValueError:
        return s


if __name__ == "__main__":
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/ADE20K/hrnet")
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/PASCAL_VOC2010/hrnet")
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/COCO_Stuff/hrnet")
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/LIP/hrnet")

    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/PASCAL_VOC2010/HRNet")
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/PASCAL_VOC2010/OCR")
    root = Path("/home/l727r/Documents/cluster-checkpoints/logs/ADE20K/HRNet")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/ADE20K/OCR")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/COCO_Stuff/OCR")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/COCO_Stuff/HRNet")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/Cityscapes/OCR")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/Cityscapes/HRNet")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/LIP/OCR")
    # root = Path("/home/l727r/Documents/cluster-checkpoints/logs/LIP/HRNet")

    eval_logs = list(root.rglob("metric_log_test.jsonl"))
    eval_logs = [file for file in eval_logs if str(file.parent.name).startswith("eval_")]
    results = []

    for eval_log in eval_logs:
        eval_dir = eval_log.parent
        train_dir = eval_dir.parent
        if not (eval_dir / ".hydra" / "overrides.yaml").exists():
            eval_overrides = []
        else:
            eval_overrides = load_yaml(eval_dir / ".hydra" / "overrides.yaml")
        train_overrides = load_yaml(train_dir / ".hydra" / "overrides.yaml")
        overrides = train_overrides + eval_overrides
        ckpt_dict = {
            "Train ID": str(eval_dir.parent.parent.name),
            "Run ID": str(eval_dir.parent.name),
            "Eval ID": str(eval_dir.name).replace("eval_", ""),
        }
        for item in overrides:
            key, sep, value = item.partition("=")
            ckpt_dict[key] = convert_value(value)

        ignore_val = ["environment", "ckpt_dir"]
        for val in ignore_val:
            if val in ckpt_dict:
                del ckpt_dict[val]

        with eval_log.open("r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()][0]
        for k, v in data.items():
            ckpt_dict[k] = v
        results.append(ckpt_dict)

    # for checkpoint_dir in checkpoint_dirs:
    #     overrides = load_yaml(checkpoint_dir / "overrides.yaml")
    #     ckpt_dict = {}
    #     for item in overrides:
    #         key, sep, value = item.partition("=")
    #         ckpt_dict[key] = convert_value(value)
    #
    #     file = Path(checkpoint_dir) / "../metric_log.jsonl"
    #     if file.exists():
    #         with file.open("r", encoding="utf-8") as f:
    #             data = [json.loads(line) for line in f if line.strip()]
    #         last_entry = data[-1]
    #         best_entry = [d for d in data if d["new_best"]][-1]
    #         ckpt_dict[f"best_LMSE"] = best_entry["best_LMSE"]
    #         ckpt_dict[f"best_epoch"] = best_entry["epoch"]
    #
    #         ckpt_dict[f"last_LMSE"] = last_entry["LMSE"]
    #         ckpt_dict[f"last_epoch"] = last_entry["epoch"]
    #
    #     results.append(ckpt_dict)
    #
    df = pd.DataFrame.from_records(results)
    df.to_csv(root / "results.csv")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)
    print(df)
