"""Participant-wise train/test split and grouped cross-validation folds.

Run:    python -m src.split            (creates the split once, then verifies it)
        python -m src.split --force    (overwrites an existing split: avoid after Step 8)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

N_TEST_PER_CLASS = 4        # participant keys per class held out for the final test
MAX_TEST_GROUP_IMAGES = 6   # keys with more images (3 per task) stay in training
N_FOLDS = 5                 # grouped CV folds inside the training set
SPLIT_FILE = config.DATA_SPLITS / "split_v1.csv"
KEEP_COLS = ["rel_path", "filename", "task", "label", "participant",
                "split_folder", "role", "fold"]


def build_group_table(df):
    """One row per participant key: its class and its number of images (both tasks)."""
    return (df.groupby("participant")
                .agg(label=("label", "first"),
                    n_classes=("label", "nunique"),
                    n_images=("filename", "size"))
                .reset_index())


def choose_test_groups(groups, n_per_class=N_TEST_PER_CLASS,
                        max_images=MAX_TEST_GROUP_IMAGES, seed=config.SEED):
    """Pick n_per_class participant keys per class for the test set, at random,
    but only among keys of standard size (large keys always stay in training)."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in sorted(groups["label"].unique()):
        eligible = sorted(groups[(groups["label"] == label) &
                                (groups["n_images"] <= max_images)]["participant"])
        chosen += [str(x) for x in rng.choice(eligible, size=n_per_class, replace=False)]
    return sorted(chosen)


def assign_folds(train_df, n_splits=N_FOLDS, seed=config.SEED):
    """Grouped, class-stratified fold number (0..n_splits-1) for every training image.
    All images of one participant key get the same fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=train_df.index)
    for k, (_, val_idx) in enumerate(
            sgkf.split(train_df, train_df["label"], groups=train_df["participant"])):
        fold.iloc[val_idx] = k
    return fold


def make_split(df):
    """Add 'role' (train/test) and 'fold' (-1 for test) columns to the inventory."""
    df = df.copy()
    groups = build_group_table(df)
    assert (groups["n_classes"] == 1).all(), "a participant key has two classes"
    test_groups = choose_test_groups(groups)
    df["role"] = np.where(df["participant"].isin(test_groups), "test", "train")
    df["fold"] = -1
    is_train = df["role"] == "train"
    df.loc[is_train, "fold"] = assign_folds(df[is_train])
    return df


def check_split(df):
    """Raise AssertionError if the split leaks or is unbalanced. Returns True if fine."""
    assert df["role"].isin(["train", "test"]).all(), "unassigned image"
    assert (df.groupby("participant")["role"].nunique() == 1).all(), \
        "a participant is in both train and test"
    assert (df.groupby("participant")["task"].nunique() == 2).all(), \
        "a participant is missing a task"
    train, test = df[df["role"] == "train"], df[df["role"] == "test"]
    assert (train["fold"] >= 0).all() and (test["fold"] == -1).all(), "bad fold values"
    assert (train.groupby("participant")["fold"].nunique() == 1).all(), \
        "a participant is spread over several folds"
    parts = [("test", test)] + [(f"fold {k}", train[train["fold"] == k])
                                for k in sorted(train["fold"].unique())]
    for name, g in parts:
        assert g["label"].nunique() == 2, f"{name} is missing a class"
    return True


def load_split(path=SPLIT_FILE):
    """Read the saved split and rebuild absolute image paths."""
    df = pd.read_csv(path)
    df["path"] = [str(config.ARCHIVE_DIR / p) for p in df["rel_path"]]
    return df


def main():
    force = "--force" in sys.argv
    if SPLIT_FILE.exists() and not force:
        print(f"{SPLIT_FILE.name} already exists: verifying it, NOT overwriting.")
        df = load_split()
    else:
        inv = pd.read_csv(config.DATA_PROCESSED / "inventory.csv")
        inv["rel_path"] = [str(Path(p).relative_to(config.ARCHIVE_DIR))
                            for p in inv["path"]]
        df = make_split(inv)
        check_split(df)
        df[KEEP_COLS].to_csv(SPLIT_FILE, index=False)
        print(f"Split saved to {SPLIT_FILE}")
    check_split(df)
    print("All leakage and balance checks passed.\n")

    groups = (df.groupby("participant")
                .agg(label=("label", "first"), role=("role", "first"),
                        fold=("fold", "first"), n_images=("filename", "size"))
                .reset_index())
    groups.to_csv(config.TABLE_DIR / "tab_03_split_groups.csv", index=False)

    print("Participant keys per role and class")
    print(groups.groupby(["role", "label"]).size().unstack("label").to_string())
    print("\nImages per role, task and class")
    print(df.groupby(["role", "task", "label"]).size().unstack("label").to_string())
    print("\nTest keys:", sorted(groups[groups["role"] == "test"]["participant"]))
    train = df[df["role"] == "train"]
    print("\nTraining folds: participant keys (both tasks)")
    print(train.drop_duplicates("participant").groupby(["fold", "label"])
                .size().unstack("label").to_string())
    print("\nTraining folds: images (both tasks)")
    print(train.groupby(["fold", "label"]).size().unstack("label").to_string())
    print("\nLargest keys and where they went")
    print(groups.sort_values("n_images", ascending=False).head(3).to_string(index=False))


if __name__ == "__main__":
    main()