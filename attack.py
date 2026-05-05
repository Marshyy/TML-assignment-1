import os
import sys
import torch
import pandas as pd
import requests
import random
import argparse
import numpy as np
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
import torchvision.transforms as transforms


# config
BASE = Path(__file__).parent
PUB_PATH = BASE / "pub.pt"
PRIV_PATH = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

BASE_URL = "http://34.63.153.158"   #DONOT CHANGE
API_KEY = "2ca707119f1972ba909063bb939c45f3"
TASK_ID = "01-mia"  #DONOT CHANGE



# dataset classes
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids = []
        self.imgs = []
        self.labels = []
        self.transform = transform

    def __getitem__(self, index):
        id_ = self.ids[index]
        img = self.imgs[index]
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return id_, img, label

    def __len__(self):
        return len(self.ids)


class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []

    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]


# load datasets
print("Loading datasets...")
pub_ds = torch.load(PUB_PATH, weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)


# normalization (same as training)
MEAN = [0.7406, 0.5331, 0.7059]
STD = [0.1491, 0.1864, 0.1301]

transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

pub_ds.transform = transform
priv_ds.transform = transform


# load model
print("Loading model...")
model = resnet18(weights=None)
model.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
model.maxpool = torch.nn.Identity()
model.fc = torch.nn.Linear(512, 9)

model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

def collate_fn(batch):
    ids = torch.tensor([b[0] for b in batch])
    images = torch.stack([b[1] for b in batch])
    labels = torch.tensor([b[2] for b in batch])
    return ids, images, labels

pub_loader  = DataLoader(pub_ds,  batch_size=256, shuffle=False, collate_fn=collate_fn)
priv_loader = DataLoader(priv_ds, batch_size=256, shuffle=False, collate_fn=collate_fn)

@torch.no_grad()
def compute_scores(loader):
    ids_out, scores_out = [], []
    for ids, images, labels in loader:
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="none")
        ids_out.extend(ids.tolist())
        scores_out.extend((-loss).tolist())
    scores = np.array(scores_out)
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return ids_out, scores

def compute_tpr_at_fpr(scores, labels, fpr_threshold=0.05):
    members = labels == 1
    non_members = labels == 0
    n_m = members.sum()
    n_nm = non_members.sum()
    best_tpr = 0.0
    for t in np.sort(scores)[::-1]:
        pred = scores >= t
        if (pred & non_members).sum() / n_nm <= fpr_threshold:
            best_tpr = max(best_tpr, (pred & members).sum() / n_m)
    return best_tpr

priv_ids, priv_scores = compute_scores(priv_loader)

df = pd.DataFrame({
    "id": [str(i) for i in priv_ids],
    "score": priv_scores
})

df.to_csv(OUTPUT_CSV, index=False)

pub_ids, pub_scores = compute_scores(pub_loader)
tpr = compute_tpr_at_fpr(pub_scores, np.array(pub_ds.membership))
print(f"TPR @ 5% FPR = {tpr:.4f}")


# submit
def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

parser = argparse.ArgumentParser(description="Submit a CSV file to the server.")
args = parser.parse_args()

submit_path = OUTPUT_CSV

if not submit_path.exists():
    die(f"File not found: {submit_path}")

try:
    with open(submit_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (submit_path.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    resp.raise_for_status()

    print("Successfully submitted.")
    print("Server response:", body)
    submission_id = body.get("submission_id")
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)



