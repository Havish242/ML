import os
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# -----------------------------
# Dataset
# -----------------------------
class SatelliteDataset(Dataset):
    def __init__(self, images_dir, masks_dir=None, size=(128,128)):
        self.images = sorted(Path(images_dir).glob("*.png"))
        self.masks = sorted(Path(masks_dir).glob("*.png")) if masks_dir else None
        self.size = size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB").resize(self.size)
        img = T.ToTensor()(img)

        if self.masks:
            mask = Image.open(self.masks[idx]).convert("L").resize(self.size)
            mask = T.ToTensor()(mask)
            mask = (mask > 0.5).float()  # binary
            return img, mask
        else:
            return img

# -----------------------------
# UNet (tiny version)
# -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = DoubleConv(3, 16)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(16, 32)

        self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d1 = self.dec1(torch.cat([self.up(e2), e1], dim=1))
        return self.out_conv(d1)

# -----------------------------
# Training
# -----------------------------
def train(train_img, train_mask, val_img, val_mask, out_dir, epochs=5):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = SatelliteDataset(train_img, train_mask)
    val_ds = SatelliteDataset(val_img, val_mask)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4)

    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}")

        # save after every epoch
        torch.save(model.state_dict(), os.path.join(out_dir, "unet.pth"))

# -----------------------------
# Inference
# -----------------------------
def infer(model_pth, images_dir, out_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_pth, map_location=device))
    model.eval()

    dataset = SatelliteDataset(images_dir)
    os.makedirs(out_dir, exist_ok=True)

    for i, img in enumerate(dataset):
        img = img.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = torch.sigmoid(model(img))[0,0].cpu().numpy()
        np.save(os.path.join(out_dir, f"pred_{i}.npy"), pred)

# -----------------------------
# Impact model (very simple)
# -----------------------------
def train_impact(metadata_csv, prob_dir, out_dir):
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error
    import joblib

    df = pd.read_csv(metadata_csv)
    X, y = [], []
    for _, row in df.iterrows():
        prob_path = Path(prob_dir) / f"{row['tile_id']}.npy"
        if not prob_path.exists():
            continue
        probs = np.load(prob_path)
        frac_damaged = (probs > 0.5).mean()
        X.append([frac_damaged])
        y.append(row["impact_score"])

    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    print("MSE:", mean_squared_error(y, preds))

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "impact_model.pkl"))

# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train_seg", "infer", "train_impact"], required=True)
    parser.add_argument("--train_img_dir")
    parser.add_argument("--train_mask_dir")
    parser.add_argument("--val_img_dir")
    parser.add_argument("--val_mask_dir")
    parser.add_argument("--out_dir", default="output")
    parser.add_argument("--model_pth")
    parser.add_argument("--images_dir")
    parser.add_argument("--metadata_csv")
    parser.add_argument("--prediction_map_dir")
    args = parser.parse_args()

    if args.mode == "train_seg":
        train(args.train_img_dir, args.train_mask_dir, args.val_img_dir, args.val_mask_dir, args.out_dir)
    elif args.mode == "infer":
        infer(args.model_pth, args.images_dir, args.out_dir)
    elif args.mode == "train_impact":
        train_impact(args.metadata_csv, args.prediction_map_dir, args.out_dir)
