"""
🌿 Crop Disease Detection - Runs in ~10 minutes
Uses Transfer Learning with MobileNetV2 (lightweight + fast)
Dataset: PlantVillage subset (via torchvision / manual sample)
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# ── 1. INSTALL CHECK ──────────────────────────────────────────────────────────
# pip install torch torchvision matplotlib pillow requests

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms, datasets
from torchvision.models import MobileNet_V2_Weights

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# ── 2. CONFIG ─────────────────────────────────────────────────────────────────
IMG_SIZE    = 128        # smaller = faster
BATCH_SIZE  = 32
EPOCHS      = 5          # enough for demo accuracy with transfer learning
LR          = 0.001
NUM_CLASSES = 5          # change based on your dataset
DATA_DIR    = "./plant_data"   # set to your dataset folder

# ── 3. SYNTHETIC DEMO DATA (if no real dataset available) ────────────────────
# Skip this block if you have real PlantVillage data

CLASS_NAMES = [
    "Tomato_Healthy",
    "Tomato_Blight",
    "Potato_Healthy",
    "Potato_Late_Blight",
    "Corn_Common_Rust"
]

def create_synthetic_dataset(root="./plant_data", n_per_class=100):
    """Creates dummy colored images per class for quick demo."""
    colors = [(120,200,80), (180,60,40), (100,180,60), (80,40,20), (210,160,50)]
    os.makedirs(root, exist_ok=True)
    for cls, color in zip(CLASS_NAMES, colors):
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n_per_class):
            arr = np.full((128,128,3), color, dtype=np.uint8)
            # Add noise to make images slightly varied
            noise = np.random.randint(-40, 40, arr.shape, dtype=np.int16)
            arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(cls_dir, f"img_{i}.jpg"))
    print(f"✅ Synthetic dataset created: {n_per_class} images x {len(CLASS_NAMES)} classes")

if not os.path.exists(DATA_DIR):
    print("📦 No dataset found — generating synthetic demo data...")
    create_synthetic_dataset(DATA_DIR, n_per_class=150)
else:
    print(f"📂 Using existing dataset at: {DATA_DIR}")

# ── 4. DATA TRANSFORMS & LOADERS ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

full_dataset = datasets.ImageFolder(DATA_DIR)
CLASS_NAMES  = full_dataset.classes
NUM_CLASSES  = len(CLASS_NAMES)
print(f"📊 Classes found ({NUM_CLASSES}): {CLASS_NAMES}")

# Split 80/20
n_train = int(0.8 * len(full_dataset))
n_val   = len(full_dataset) - n_train
train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

# Apply transforms
train_ds.dataset.transform = train_transform
val_ds.dataset.transform   = val_transform

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"✅ Train: {n_train} | Val: {n_val}")

# ── 5. MODEL — MobileNetV2 (fast transfer learning) ──────────────────────────
def build_model(num_classes):
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    # Freeze feature extractor
    for param in model.features.parameters():
        param.requires_grad = False
    # Replace classifier
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return model.to(DEVICE)

model = build_model(NUM_CLASSES)
print(f"✅ MobileNetV2 loaded — trainable params: "
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ── 6. TRAINING ───────────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if train:
                optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total

print("\n🚀 Training started...\n")
start = time.time()

for epoch in range(1, EPOCHS + 1):
    t_loss, t_acc = run_epoch(train_loader, train=True)
    v_loss, v_acc = run_epoch(val_loader,   train=False)
    scheduler.step()
    history["train_loss"].append(t_loss)
    history["val_loss"].append(v_loss)
    history["train_acc"].append(t_acc)
    history["val_acc"].append(v_acc)
    elapsed = time.time() - start
    print(f"Epoch {epoch}/{EPOCHS} | "
          f"Train Loss: {t_loss:.4f} Acc: {t_acc*100:.1f}% | "
          f"Val Loss: {v_loss:.4f} Acc: {v_acc*100:.1f}% | "
          f"Time: {elapsed:.0f}s")

print(f"\n✅ Training complete in {(time.time()-start)/60:.1f} minutes")

# ── 7. SAVE MODEL ─────────────────────────────────────────────────────────────
torch.save({
    "model_state": model.state_dict(),
    "classes":     CLASS_NAMES,
    "img_size":    IMG_SIZE
}, "crop_disease_model.pth")
print("💾 Model saved: crop_disease_model.pth")

# ── 8. PLOT RESULTS ───────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
epochs = range(1, EPOCHS + 1)

ax1.plot(epochs, history["train_loss"], "b-o", label="Train")
ax1.plot(epochs, history["val_loss"],   "r-o", label="Val")
ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True)

ax2.plot(epochs, [a*100 for a in history["train_acc"]], "b-o", label="Train")
ax2.plot(epochs, [a*100 for a in history["val_acc"]],   "r-o", label="Val")
ax2.set_title("Accuracy (%)"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True)

plt.suptitle("🌿 Crop Disease Detection — Training Results", fontsize=13)
plt.tight_layout()
plt.savefig("training_results.png", dpi=120)
plt.show()
print("📊 Plot saved: training_results.png")

# ── 9. INFERENCE FUNCTION ─────────────────────────────────────────────────────
def predict_image(image_path, model_path="crop_disease_model.pth"):
    """Run inference on a single image."""
    checkpoint  = torch.load(model_path, map_location=DEVICE)
    classes     = checkpoint["classes"]
    img_size    = checkpoint["img_size"]

    model_inf = build_model(len(classes))
    model_inf.load_state_dict(checkpoint["model_state"])
    model_inf.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out   = model_inf(tensor)
        probs = torch.softmax(out, dim=1)[0]
        idx   = probs.argmax().item()

    print(f"\n🌱 Prediction: {classes[idx]}")
    print(f"   Confidence: {probs[idx]*100:.1f}%")
    for i, (cls, p) in enumerate(zip(classes, probs)):
        bar = "█" * int(p * 20)
        print(f"   {cls:<30} {bar} {p*100:.1f}%")
    return classes[idx], probs[idx].item()

# ── 10. DEMO PREDICTION ───────────────────────────────────────────────────────
# Predict on a random val image
sample_path = None
for cls in CLASS_NAMES:
    folder = os.path.join(DATA_DIR, cls)
    if os.path.exists(folder):
        files = os.listdir(folder)
        if files:
            sample_path = os.path.join(folder, files[0])
            break

if sample_path:
    print(f"\n🔍 Running prediction on: {sample_path}")
    predict_image(sample_path)

print("\n🎉 Done! To predict your own image:")
print('   predict_image("path/to/your/leaf.jpg")')
