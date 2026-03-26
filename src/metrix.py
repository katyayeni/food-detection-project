import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- SETTINGS ----------------
MODEL_PATH = "efficientnet_food101.pth"
DATA_DIR = "split_data/val"
BATCH_SIZE = 64
DEVICE = "cpu"

print("Using device:", DEVICE)
torch.set_num_threads(4)

# ---------------- TRANSFORMS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD DATA ----------------
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = dataset.classes
num_classes = len(class_names)

print("Total Images Used:", len(dataset))
print("Total Classes:", num_classes)

# ---------------- LOAD MODEL ----------------
model = efficientnet_b0()

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

# ---------------- EVALUATION ----------------
all_preds = []
all_labels = []

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(dataloader):

        print(f"Processing batch {batch_idx+1}/{len(dataloader)}")

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# convert to numpy
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# ---------------- METRICS ----------------
accuracy = accuracy_score(all_labels, all_preds)

precision = precision_score(
    all_labels,
    all_preds,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_preds,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_preds,
    average='weighted',
    zero_division=0
)

print("\n========= FINAL METRICS =========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("=================================\n")

# ---------------- CLASSIFICATION REPORT ----------------
print("Classification Report:\n")

print(classification_report(
    all_labels,
    all_preds,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(
    all_labels,
    all_preds,
    labels=list(range(num_classes))
)

plt.figure(figsize=(8,6))   # smaller size

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=False,
    yticklabels=False,
    cbar=False
)

plt.title("Confusion Matrix (Food101)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()