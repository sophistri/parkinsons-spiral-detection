"""create and inspect an inventory of the dataset images. run with: python -m src.data_inspect"""
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import re;

from src import config

IMG_EXT = {".png", ".jpg", ".jpeg"}
TASKS = {"spiral", "wave"}
SPLITS = {"training": "training", "testing": "testing"}
LABELS = {"healthy": "healthy", "parkinson": "parkinson", "parkinsons": "parkinson"}


def find_images(root):
    """Return a sorted list of all image files under root (searches subfolders)."""
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


def parse_path(path, root):
    """Read task, dataset split and class from the folder names.
    Only folders BELOW root are used, and names must match exactly,
    so a parent folder called 'parkinsons-drawings' is not mistaken for a label."""
    folders = [p.lower() for p in path.relative_to(root).parts[:-1]]
    task = next((f for f in folders if f in TASKS), None)
    split = next((SPLITS[f] for f in folders if f in SPLITS), None)
    label = next((LABELS[f] for f in folders if f in LABELS), None)
    return task, split, label


def build_inventory(root):
    """One row per image: path, filename, task, split_folder, label, size, mode."""
    root = Path(root)
    rows = []
    for p in find_images(root):
        task, split, label = parse_path(p, root)
        with Image.open(p) as im:          # reads the header only, fast
            width, height = im.size
            mode = im.mode
        rows.append({
            "path": str(p), "filename": p.name, "task": task,
            "split_folder": split, "label": label,
            "width": width, "height": height, "mode": mode,
            "file_kb": round(p.stat().st_size / 1024, 1),
        })
    return pd.DataFrame(rows)


def summarize_counts(df):
    """Counts per task x dataset-split x class."""
    return (df.groupby(["task", "split_folder", "label"], dropna=False)
            .size().rename("n_images").reset_index())


def filename_patterns(df):
    """Replace every digit with '#' and count patterns. Reveals the naming scheme
    (for example whether an ID is inside the filename) without assuming one."""
    return (df["filename"].str.replace(r"\d", "#", regex=True)
            .value_counts().rename_axis("pattern").reset_index(name="count"))


def find_duplicates(df):
    """Hash every file. Return rows whose bytes are identical to another file."""
    df = df.copy()
    df["md5"] = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in df["path"]]
    return df[df.duplicated("md5", keep=False)].sort_values("md5")


def show_samples(df, task, n=4, save_name=None):
    """Grid of n random images per class for one task."""
    labels = sorted(df["label"].dropna().unique())
    fig, axes = plt.subplots(len(labels), n, figsize=(3 * n, 3 * len(labels)),
                            squeeze=False)
    for r, label in enumerate(labels):
        subset = df[(df["task"] == task) & (df["label"] == label)]
        one_per_person = subset.drop_duplicates("participant")  # one image per key
        picks = one_per_person.sample(min(n, len(one_per_person)),
                                        random_state=config.SEED)
        for c in range(n):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(picks):
                ax.imshow(Image.open(picks.iloc[c]["path"]))
                ax.set_title(f"{label}\n{picks.iloc[c]['filename']}", fontsize=8)
    fig.suptitle(f"Random {task} samples")
    fig.tight_layout()
    if save_name:
        fig.savefig(config.FIG_DIR / save_name, dpi=150)
    return fig


# Expected name: V<number><H|P><E|O><number>.png
FNAME_RE = re.compile(r"^\s*V(\d+)([HP])([EO])(\d+)\.(png|jpe?g)$", re.I)
GROUP_OF = {"H": "healthy", "P": "parkinson"}
TASK_OF = {"E": "spiral", "O": "wave"}


def add_id_columns(df):
    """Parse the number after 'V' and the drawing number from filenames, build a
    candidate participant key, and flag filenames that contradict their folder."""
    df = df.copy()
    parsed = df["filename"].str.extract(FNAME_RE)
    df["volunteer"] = pd.to_numeric(parsed[0])
    df["group_code"] = parsed[1].str.upper()
    df["task_code"] = parsed[2].str.upper()
    df["drawing_no"] = pd.to_numeric(parsed[3])
    df["participant"] = (df["label"] + "_V" +
                        df["volunteer"].astype("Int64").astype(str).str.zfill(2))
    df["name_matches_folder"] = (df["group_code"].map(GROUP_OF) == df["label"]) & \
                                (df["task_code"].map(TASK_OF) == df["task"])
    return df


def participant_summary(df):
    """Per task and class: how many candidate participants, and how many
    drawings the smallest and largest contributor made."""
    per = df.groupby(["task", "label", "participant"]).size()
    return (per.groupby(level=["task", "label"])
            .agg(n_participants="size", min_drawings="min", max_drawings="max")
            .reset_index())


def split_overlap(df):
    """Candidate participants that appear in BOTH the dataset's training
    and testing folders (a sign the dataset's own split leaks)."""
    rows = []
    for (task, label), g in df.groupby(["task", "label"]):
        tr = set(g[g["split_folder"] == "training"]["participant"])
        te = set(g[g["split_folder"] == "testing"]["participant"])
        rows.append({"task": task, "label": label, "n_train": len(tr),
                    "n_test": len(te), "in_both": len(tr & te)})
    return pd.DataFrame(rows)


def task_consistency(df):
    """Are the same participant keys present in both spiral and wave?"""
    rows = []
    for label, g in df.groupby("label"):
        sp = set(g[g["task"] == "spiral"]["participant"])
        wv = set(g[g["task"] == "wave"]["participant"])
        rows.append({"label": label, "spiral": len(sp), "wave": len(wv),
                    "in_both_tasks": len(sp & wv)})
    return pd.DataFrame(rows)

def participant_table(df):
    """One row per participant key (spiral task): drawings in the dataset's
    training and testing folders, plus the total."""
    sp = df[df["task"] == "spiral"]
    t = sp.pivot_table(index=["label", "participant"], columns="split_folder",
                        values="filename", aggfunc="count", fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.reset_index()


def main(root=config.DATA_RAW / "kmader_parkinsons_drawings" / "archive"):
    df = add_id_columns(build_inventory(root))
    print(f"Images found: {len(df)}")
    print(f"Missing task/label: {df['task'].isna().sum()} / {df['label'].isna().sum()}")
    print(f"Filenames not matching the pattern: {df['volunteer'].isna().sum()}")
    print(f"Filename code contradicts folder: {(~df['name_matches_folder']).sum()}")

    print("\nCounts per task, dataset split and class")
    print(summarize_counts(df).to_string(index=False))

    print("\nCandidate participants and drawings per participant")
    print(participant_summary(df).to_string(index=False))
    print("\nParticipant keys in BOTH the dataset's train and test folders")
    print(split_overlap(df).to_string(index=False))
    print("\nSame participant keys in both tasks?")
    print(task_consistency(df).to_string(index=False))

    print("\nDrawings per participant key (spiral, parkinson) - full list")
    sub = df[(df["task"] == "spiral") & (df["label"] == "parkinson")]
    print(sub.groupby("participant").size().sort_index().to_string())

    dups = find_duplicates(df)
    print(f"\nExact duplicate files: {len(dups)}")

    out = config.DATA_PROCESSED / "inventory.csv"
    df.to_csv(out, index=False)
    print(f"\nInventory saved to {out}")
    for task in sorted(TASKS):
        show_samples(df, task, save_name=f"fig_02_samples_{task}.png")

    table = participant_table(df)
    table.to_csv(config.TABLE_DIR / "tab_02_participants.csv", index=False)
    print(f"Participant table saved ({len(table)} rows)")

if __name__ == "__main__":
    main()