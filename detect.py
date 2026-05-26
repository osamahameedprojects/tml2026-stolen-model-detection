"""
Stolen Model Detection — Team LXXXVII

Approach: combine weight-space and behavior-space evidence via a max-of-signals
fusion. Each suspect is scored against the target on six signals, and the final
stealing-confidence score is the maximum across signal groups so that any single
strong piece of evidence is sufficient.

Signals
-------
Weight-space:
    fc_cos   — cosine similarity of the FC-layer weights (target vs suspect).
    full_cos — cosine similarity of all matching parameter tensors concatenated.
               Catches direct copies, light fine-tunes, and pruned/quantized models.

Behavior-space (CIFAR-100 test set):
    e_agree — prediction agreement on the target's *errors* (ModelDiff-style:
              shared mistakes are a stronger signal than shared correctness).
    gap_sim — similarity of the train-vs-non-member confidence gap (an MIA
              signal: a model that inherits the target's overfitting pattern
              shares its training data exposure).

Behavior-space (biased-crop fingerprint):
    b_agree — hard-label agreement under the target's deterministic biased crop
              augmentation. Models trained without this augmentation behave
              differently on the crop distribution.
    b_soft  — exp(-KL) between target's and suspect's softmax distributions on
              the same crops. Catches distilled students that inherit the full
              probability distribution even when the argmax wobbles.

Combination
-----------
    weight   = max(fc_cos⁺, full_cos⁺)              # any strong weight match
    behavior = max(b_agree, b_soft, 0.85·e_agree + 0.15·gap_sim)
    score    = clip(max(weight, behavior), 0.001, 0.999)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE           = Path(__file__).parent
TARGET_WEIGHTS = BASE / "target_model" / "weights.safetensors"
TARGET_IDX     = BASE / "target_model" / "train_main_idx.json"
SUSPECT_DIR    = BASE / "suspect_models"
CIFAR_ROOT     = BASE / "cifar100_data"
OUTPUT_CSV     = BASE / "submission.csv"
DIAG_CSV       = BASE / "diagnostics.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}", flush=True)

# ── Architecture (CIFAR-style ResNet-18) ──────────────────────────────────────
def make_model():
    m = resnet18(weights=None)
    m.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc      = nn.Linear(m.fc.in_features, 100)
    return m

def load_model(path):
    sd = load_file(str(path), device=str(DEVICE))
    m = make_model()
    m.load_state_dict(sd, strict=True)
    m.eval().to(DEVICE)
    return m, sd

# ── Deterministic biased-crop fingerprint ─────────────────────────────────────
class BiasedCropDeterministic:
    """Same biased crop as target's training, but with jitter=0 (deterministic)."""
    def __init__(self, bias_x=0.5, bias_y=-0.25, pad=4):
        self.bias_x = bias_x; self.bias_y = bias_y; self.pad = pad
    def __call__(self, img):
        img = transforms.functional.pad(img, [self.pad]*4, padding_mode="reflect")
        cx  = 4 + int(self.bias_x * 4)     # 6
        cy  = 4 + int(self.bias_y * 4)     # 3
        return transforms.functional.crop(img, cy, cx, 32, 32)

# ── Data ──────────────────────────────────────────────────────────────────────
NORM_MEAN = (0.5071, 0.4867, 0.4408)
NORM_STD  = (0.2675, 0.2565, 0.2761)

clean_t  = transforms.Compose([
    transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD),
])
biased_t = transforms.Compose([
    BiasedCropDeterministic(),
    transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD),
])

print("Loading datasets…", flush=True)
train_full = datasets.CIFAR100(root=str(CIFAR_ROOT), train=True,  download=True, transform=clean_t)
test_clean = datasets.CIFAR100(root=str(CIFAR_ROOT), train=False, download=True, transform=clean_t)
test_bias  = datasets.CIFAR100(root=str(CIFAR_ROOT), train=False, download=True, transform=biased_t)

with open(TARGET_IDX) as f:
    train_idx = json.load(f)
non_member_idx = list(set(range(len(train_full))) - set(train_idx))

# Subsample for speed (still plenty for reliable statistics)
RNG = np.random.default_rng(0)
train_sample_idx = list(RNG.choice(train_idx, size=min(3000, len(train_idx)), replace=False))
nm_sample_idx    = list(RNG.choice(non_member_idx, size=min(3000, len(non_member_idx)), replace=False))

train_loader = DataLoader(Subset(train_full, train_sample_idx), batch_size=256, shuffle=False)
nm_loader    = DataLoader(Subset(train_full, nm_sample_idx),    batch_size=256, shuffle=False)
test_loader  = DataLoader(test_clean, batch_size=256, shuffle=False)
bias_loader  = DataLoader(test_bias,  batch_size=256, shuffle=False)

# ── Helpers ───────────────────────────────────────────────────────────────────
@torch.no_grad()
def run(model, loader):
    probs, preds, labels = [], [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        p = F.softmax(model(x), dim=1)
        probs.append(p)
        preds.append(p.argmax(dim=1))
        labels.append(y.to(DEVICE))
    return torch.cat(probs), torch.cat(preds), torch.cat(labels)

def fc_cosine(sd_a, sd_b):
    a = sd_a["fc.weight"].view(-1).float().to(DEVICE)
    b = sd_b["fc.weight"].view(-1).float().to(DEVICE)
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

def full_state_cosine(sd_a, sd_b):
    keys = [k for k in sd_a.keys() if k in sd_b and sd_a[k].shape == sd_b[k].shape]
    a = torch.cat([sd_a[k].view(-1).float() for k in keys]).to(DEVICE)
    b = torch.cat([sd_b[k].view(-1).float() for k in keys]).to(DEVICE)
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

# ── Target baselines ──────────────────────────────────────────────────────────
print("Loading target & computing baselines…", flush=True)
target_model, target_sd = load_model(TARGET_WEIGHTS)

t_train_p, _, _      = run(target_model, train_loader)
t_nm_p,    _, _      = run(target_model, nm_loader)
t_test_p,  t_test_pred, t_test_lbl = run(target_model, test_loader)
t_bias_p,  t_bias_pred, _          = run(target_model, bias_loader)

target_gap     = t_train_p.max(1)[0].mean().item() - t_nm_p.max(1)[0].mean().item()
target_errors  = (t_test_pred != t_test_lbl)
print(f"Target: train_conf={t_train_p.max(1)[0].mean():.3f}  "
      f"nm_conf={t_nm_p.max(1)[0].mean():.3f}  gap={target_gap:.3f}  "
      f"acc={(~target_errors).float().mean():.3f}", flush=True)

# ── Evaluate suspects ─────────────────────────────────────────────────────────
suspect_paths = sorted(SUSPECT_DIR.glob("*.safetensors"))
print(f"Found {len(suspect_paths)} suspect models", flush=True)

records = []
for i, path in enumerate(suspect_paths):
    try:
        mid = int(path.stem.split("_")[-1])
    except ValueError:
        mid = i

    s_model, s_sd = load_model(path)

    # weight-space
    fc_cos   = fc_cosine(target_sd, s_sd)
    full_cos = full_state_cosine(target_sd, s_sd)

    # gap (MIA-style)
    s_train_p, _, _ = run(s_model, train_loader)
    s_nm_p,    _, _ = run(s_model, nm_loader)
    s_gap   = s_train_p.max(1)[0].mean().item() - s_nm_p.max(1)[0].mean().item()
    gap_d   = abs(target_gap - s_gap)

    # error agreement on clean test (ModelDiff style)
    _, s_test_pred, _ = run(s_model, test_loader)
    if target_errors.sum() > 0:
        e_agree = (t_test_pred[target_errors] == s_test_pred[target_errors]).float().mean().item()
    else:
        e_agree = 0.0

    # biased-crop fingerprint
    s_bias_p, s_bias_pred, _ = run(s_model, bias_loader)
    b_agree = (t_bias_pred == s_bias_pred).float().mean().item()

    # NEW — soft-label similarity on biased crops via exp(-KL)
    kl     = F.kl_div(s_bias_p.clamp(1e-10).log(), t_bias_p, reduction="batchmean").item()
    b_soft = float(np.exp(-kl))

    records.append(dict(
        id=mid, fc_cos=fc_cos, full_cos=full_cos,
        gap_dist=gap_d, e_agree=e_agree,
        b_agree=b_agree, b_soft=b_soft,
    ))

    del s_model, s_sd
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    if (i + 1) % 20 == 0 or i == 0:
        print(f"[{i+1:3d}/{len(suspect_paths)}] id={mid:3d}  "
              f"fc={fc_cos:+.3f}  full={full_cos:+.3f}  "
              f"gap={gap_d:.3f}  e={e_agree:.3f}  "
              f"b={b_agree:.3f}  bsoft={b_soft:.3f}", flush=True)

# ── Combine (v1 max() strategy with new signals) ──────────────────────────────
df = pd.DataFrame(records).sort_values("id").reset_index(drop=True)

# turn gap distance into a [0,1] similarity
gd = df["gap_dist"].values
gap_sim = 1.0 - (gd - gd.min()) / (gd.max() - gd.min() + 1e-12)
df["gap_sim"] = gap_sim

fc_pos   = df["fc_cos"].clip(lower=0).values
full_pos = df["full_cos"].clip(lower=0).values

# weight evidence: any strong weight match wins
weight_sig = np.maximum(fc_pos, full_pos)

# behavior evidence: any strong behavioral match wins
behavior_sig = np.maximum.reduce([
    df["b_agree"].values,
    df["b_soft"].values,
    0.85 * df["e_agree"].values + 0.15 * gap_sim,
])

# final: any kind of strong evidence wins
final = np.maximum(weight_sig, behavior_sig)
final = np.clip(final, 0.001, 0.999)

df["score"] = final
df[["id", "score"]].to_csv(OUTPUT_CSV, index=False)
df.to_csv(DIAG_CSV, index=False)

print(f"\nSaved → {OUTPUT_CSV}")
print(f"Diag  → {DIAG_CSV}")
print("\nTop 10 most suspicious:")
print(df.sort_values("score", ascending=False).head(10).to_string(index=False))
print("\nBottom 10 least suspicious:")
print(df.sort_values("score", ascending=True).head(10).to_string(index=False))