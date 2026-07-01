import os
import string
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torchvision import transforms
from transformers import get_cosine_schedule_with_warmup

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
CNN_HIDDEN      = 256       # GAP output channels — replaces VISION_HIDDEN=768
NUM_CHARS       = 6
NUM_CLASSES     = 36
TRAIN_RATIO     = 0.85
BATCH_SIZE      = 32        # CNN is lighter, can afford larger batches
NUM_EPOCHS      = 30        # CNNs train faster per epoch, run longer
LR              = 3e-4      # single LR — no backbone/head split needed
WEIGHT_DECAY    = 1e-4
CHECKPOINT_DIR  = "checkpoints"
PATIENCE        = 8

IMAGE_DIR   = "cig_ps/train_images"
LABELS_PATH = "cig_ps/train-labels.csv"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


# ─────────────────────────────────────────────
# 1. Augmentation — same as before
# ─────────────────────────────────────────────
train_augment = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),   # grayscale-style norm works fine for CAPTCHA
])

val_augment = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ─────────────────────────────────────────────
# 2. Label vocabulary — unchanged
# ─────────────────────────────────────────────
vocab      = string.ascii_uppercase + string.digits
char_to_id = {char: idx for idx, char in enumerate(vocab)}
id_to_char = {idx: char for idx, char in enumerate(vocab)}

def encode_label(label_str):
    return torch.tensor([char_to_id[c] for c in label_str.upper()], dtype=torch.long)

def decode_tensor(tensor_row):
    return "".join([id_to_char[int(idx)] for idx in tensor_row])


# ─────────────────────────────────────────────
# 3. Dataset — no image_processor needed anymore
# ─────────────────────────────────────────────
class CaptchaDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"pixel_values": image, "labels": self.labels[idx]}


# ─────────────────────────────────────────────
# 4. Load data — unchanged
# ─────────────────────────────────────────────
data = pd.read_csv(LABELS_PATH)
image_paths, target_tensors = [], []

for idx, row in data.iterrows():
    img_name = row["image"]
    lbl_text = row["text"]
    if pd.isna(img_name) or pd.isna(lbl_text):
        continue
    img_name = str(img_name).strip()
    lbl_text = str(lbl_text).strip().upper()
    if len(lbl_text) != 6:
        print(f"Warning: Skipping row {idx}, invalid label: '{lbl_text}'")
        continue
    full_path = os.path.join(IMAGE_DIR, img_name)
    if os.path.exists(full_path):
        try:
            image_paths.append(full_path)
            target_tensors.append(encode_label(lbl_text))
        except KeyError as e:
            print(f"Skipping row {idx}: invalid char {e}")
    else:
        print(f"Warning: {img_name} not found.")

print(f"\nLoaded {len(image_paths)} valid samples.")

n_total = len(image_paths)
n_train = int(n_total * TRAIN_RATIO)
indices  = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
train_idx, val_idx = indices[:n_train], indices[n_train:]

train_dataset = CaptchaDataset(
    [image_paths[i] for i in train_idx],
    [target_tensors[i] for i in train_idx],
    transform=train_augment,
)
val_dataset = CaptchaDataset(
    [image_paths[i] for i in val_idx],
    [target_tensors[i] for i in val_idx],
    transform=val_augment,
)




# ─────────────────────────────────────────────
# 5. Custom CNN backbone
#    Replaces DINOv2. Produces (B, 256) via GAP
#    — analogous to the CLS token from DINOv2.
# ─────────────────────────────────────────────
class ConvBlock(nn.Module):
    """Conv → BN → ReLU → MaxPool"""
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CaptchaCNN(nn.Module):
    """
    Lightweight CNN backbone for CAPTCHA images.

    Input:  (B, 3, 224, 224)
    Output: (B, 256)  — equivalent to the CLS token from DINOv2

    Spatial reduction:
        224 → 112 (block1) → 56 (block2) → 28 (block3) → 1 (GAP)
    """
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.block1 = ConvBlock(3,   64)          # 224→112, 64ch
        self.block2 = ConvBlock(64,  128)         # 112→56,  128ch
        self.block3 = ConvBlock(128, hidden_dim)  # 56→28,   256ch
        self.gap     = nn.AdaptiveAvgPool2d(1)    # 28→1 (Global Average Pool)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.block1(x)   # (B, 64,  112, 112)
        x = self.block2(x)   # (B, 128,  56,  56)
        x = self.block3(x)   # (B, 256,  28,  28)
        x = self.gap(x)      # (B, 256,   1,   1)
        x = x.flatten(1)     # (B, 256)
        return self.dropout(x)


# ─────────────────────────────────────────────
# 6. Multi-head classifier — same as before,
#    just hidden dim 256 instead of 768
# ─────────────────────────────────────────────
class CaptchaMultiHeadClassifier(nn.Module):
    """One MLP head per character position, all reading from the same (B, 256) feature."""
    def __init__(self, num_chars=6, num_classes=36, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )
            for _ in range(num_chars)
        ])

    def forward(self, features):
        # features: (B, 256)
        return torch.stack([h(features) for h in self.heads], dim=1)  # (B, 6, 36)


# ─────────────────────────────────────────────
# 7. Instantiate — single unified model
# ─────────────────────────────────────────────
backbone   = CaptchaCNN(hidden_dim=CNN_HIDDEN).to(device)
classifier = CaptchaMultiHeadClassifier(
    num_chars=NUM_CHARS,
    num_classes=NUM_CLASSES,
    hidden_dim=CNN_HIDDEN,
    dropout=0.3,
).to(device)

total_params = sum(p.numel() for p in backbone.parameters()) + \
               sum(p.numel() for p in classifier.parameters())
print(f"Total parameters: {total_params:,}")  # ~1.5M vs DINOv2's ~86M


# ─────────────────────────────────────────────
# 8. Optimizer — single LR (no backbone/head split)
# ─────────────────────────────────────────────



# ─────────────────────────────────────────────
# 9. Accuracy helpers — unchanged
# ─────────────────────────────────────────────
def sequence_accuracy(outputs, targets):
    pred_ids = torch.argmax(outputs, dim=2)
    return (pred_ids == targets).all(dim=1).float().mean().item()

def char_accuracy(outputs, targets):
    pred_ids = torch.argmax(outputs, dim=2)
    return (pred_ids == targets).float().mean().item()


# ─────────────────────────────────────────────
# 10. Training loop — same structure, no image_processor
# ─────────────────────────────────────────────
best_val_loss    = float("inf")
patience_counter = 0


# Everything above this stays as-is: imports, config, dataset, model definitions

if __name__ == "__main__":
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    # Optimizer & scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(
        list(backbone.parameters()) + list(classifier.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    total_steps = NUM_EPOCHS * len(train_loader)
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.05 * total_steps),
        num_training_steps=total_steps,
    )

    # Training loop
    best_val_loss    = float("inf")
    patience_counter = 0
    print("training ")

    for epoch in range(NUM_EPOCHS):
        backbone.train()
        classifier.train()
        total_train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            pixel_values = batch["pixel_values"].to(device)
            targets = batch["labels"].to(device)

            features = backbone(pixel_values)  # (B, 256)
            outputs = classifier(features)  # (B, 6, 36)
            loss = criterion(outputs.transpose(1, 2), targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(classifier.parameters()),
                max_norm=1.0,
            )
            optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()

        avg_train = total_train_loss / len(train_loader)

        backbone.eval()
        classifier.eval()
        total_val_loss = total_seq_acc = total_char_acc = 0.0

        with torch.inference_mode():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device)
                targets = batch["labels"].to(device)

                features = backbone(pixel_values)
                outputs = classifier(features)

                loss = criterion(outputs.transpose(1, 2), targets)
                total_val_loss += loss.item()
                total_seq_acc += sequence_accuracy(outputs, targets)
                total_char_acc += char_accuracy(outputs, targets)

        avg_val = total_val_loss / len(val_loader)
        avg_seq_acc = total_seq_acc / len(val_loader)
        avg_char_acc = total_char_acc / len(val_loader)

        print(
            f"Epoch {epoch + 1:02d}/{NUM_EPOCHS} | "
            f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
            f"Char Acc: {avg_char_acc:.3f} | Seq Acc: {avg_seq_acc:.3f}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save(
                {"backbone": backbone.state_dict(), "classifier": classifier.state_dict()},
                os.path.join(CHECKPOINT_DIR, "best_cnn_captcha.pt"),
            )
            print(f"  ✓ Checkpoint saved (val_loss={avg_val:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    # ─────────────────────────────────────────────
    # 11. Inference
    # ─────────────────────────────────────────────
    print("\n─── Inference Sample Predictions ───")
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "best_cnn_captcha.pt"), weights_only=True)
    backbone.load_state_dict(ckpt["backbone"])
    classifier.load_state_dict(ckpt["classifier"])
    backbone.eval()
    classifier.eval()

    with torch.inference_mode():
        for i in range(min(5, len(val_dataset))):
            sample = val_dataset[i]
            pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
            gt = sample["labels"]

            features = backbone(pixel_values)
            outputs = classifier(features)
            pred_ids = torch.argmax(outputs, dim=2).squeeze(0).cpu()

            match = "✓" if decode_tensor(pred_ids) == decode_tensor(gt) else "✗"
            print(f"[{i}] {match} GT: {decode_tensor(gt)} | Pred: {decode_tensor(pred_ids)}")



