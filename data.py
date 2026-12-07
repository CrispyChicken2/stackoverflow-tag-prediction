"""Load the Stack Overflow posts and build the train / validation / test split shared by both models."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "stackoverflow_posts.csv"
MIN_POSTS_PER_CLASS = 30
SEED = 42


def load_posts(csv_path=CSV_PATH):
    """One row per post: its title and its primary tag (the tag at position 0)."""
    rows = pd.read_csv(csv_path)
    posts = rows[rows["tag_position"] == 0][["post_id", "title", "tag_name"]]
    posts = posts.drop_duplicates("post_id").rename(columns={"tag_name": "tag"})
    posts["title"] = posts["title"].fillna("").str.strip()
    posts = posts[posts["title"] != ""]
    return posts.reset_index(drop=True)


def keep_classes(posts, min_posts=MIN_POSTS_PER_CLASS):
    """Keep posts whose primary tag is the primary tag of at least `min_posts` posts."""
    counts = posts["tag"].value_counts()
    classes = sorted(counts[counts >= min_posts].index)
    return posts[posts["tag"].isin(classes)].reset_index(drop=True), classes


def split(posts, seed=SEED):
    """Stratified 80 / 10 / 10 split into train, validation and test."""
    train, rest = train_test_split(posts, test_size=0.2, stratify=posts["tag"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["tag"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits():
    posts, classes = keep_classes(load_posts())
    train, val, test = split(posts)
    return train, val, test, classes


if __name__ == "__main__":
    train, val, test, classes = load_splits()
    print(f"{len(classes)} classes, {len(train)} train / {len(val)} validation / {len(test)} test posts")
