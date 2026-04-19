import os
import cv2
import numpy as np
import random
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from copy import deepcopy


class FaceDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, transforms=None, img_dir='.'):
        self.pairs = pairs
        self.transforms = transforms or T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p1, p2, label = self.pairs[idx]
        img1 = cv2.imread(os.path.join(img_dir, p1))
        img2 = cv2.imread(os.path.join(img_dir, p2))

        # Convert BGR → RGB (the code from points.py uses this step) [1]
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        if self.transforms:
            img1 = self.transforms(T.ToPILImage()(img1))
            img2 = self.transforms(T.ToPILImage()(img2))

        return img1, img2, torch.tensor(label, dtype=torch.float32)

# Load pretrained ResNet‑18, mimic the initialization from points.py [1]
backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# Extract the feature vector that comes right before the final classification layer
layer4_features = None
def get_layer4_output(module, input, output):
    global layer4_features
    layer4_features = output

layer4 = backbone.layer4
layer4.register_forward_hook(get_layer4_output)

avgpool_emb = None
def get_pool_output(module, input, output):
    global avgpool_emb
    avgpool_emb = output

backbone.avgpool.register_forward_hook(get_pool_output)

# Dummy forward to trigger hook registration (same trick used in points.py) [1]
dummy_input = torch.randn(1, 3, 224, 224)
_ = backbone(dummy_input)

def embed(image_tensor: torch.Tensor) -> torch.Tensor:
    """Return L2‑normalized feature vector for a single image."""
    with torch.no_grad():
        backbone.eval()
        _ = backbone(image_tensor)            # forward pass triggers hooks
        feat = layer4_features                 # shape (C, H, W)
        feat = feat.squeeze()                  # global avg‑pool already done
        # L2 normalization (same as in points.py) [1]
        feat = feat / feat.norm(p=2, dim=0, keepdim=True)
        return feat

class SiameseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = backbone         # already instantiated above
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        f1 = embed(x1)                     # (C,)
        f2 = embed(x2)                     # (C,)
        dist = torch.norm(f1 - f2, p=2)   # Euclidean distance
        similarity = self.sigmoid(-dist)  # similarity ≈ probability of match
        return similarity, dist

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for img1, img2, label in loader:
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)

        optimizer.zero_grad()
        out, _ = model(img1, img2)
        loss = criterion(out.squeeze(), label)       # BCE on similarity
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * img1.size(0)

    return total_loss / len(dataset)


def evaluate(model, loader, device):
    model.eval()
    bce_sum = 0.0
    n_samples = 0
    with torch.no_grad():
        for img1, img2, label in loader:
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            sim, _ = model(img1, img2)
            loss = criterion(sim.squeeze(), label)
            bce_sum += loss.item() * img1.size(0)
            n_samples += img1.size(0)

    avg_bce = bce_sum / n_samples
    return avg_bce

# ------------------- Main entry point -------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SiameseNet().to(device)

ckpt_path = "siamese_resnet18.pth"

if os.path.exists(ckpt_path):
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print("✅ Loaded pretrained weights.")

# Assume we already have a FaceDataset instance called `full_dataset`
full_loader = torch.utils.data.DataLoader(full_dataset, batch_size=32,
                                          shuffle=True, num_workers=0)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.BCELoss()

# Train only if we do not have a checkpoint yet
if not os.path.exists(ckpt_path):
    epochs = 5
    for epoch in range(epochs):
        loss = train_one_epoch(model, full_loader, optimizer,
                               criterion, device)
        print(f"Epoch {epoch+1}/{epochs} – avg BCE: {loss:.4f}")
    # Save weights after training
    torch.save(model.state_dict(), ckpt_path)
    print("💾 Model saved to", ckpt_path)

def test_specific_pair(model, img_dir):
    # Pick a random pair from the dataset
    idx = random.randint(0, len(full_dataset) - 1)
    p1, p2, label = full_dataset.pairs[idx]
    img1_path, img2_path = os.path.join(img_dir, p1), os.path.join(img_dir, p2)

    img1 = cv2.imread(img1_path); img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.imread(img2_path); img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    tensor1 = full_dataset.transforms(T.ToPILImage()(img1))
    tensor2 = full_dataset.transforms(T.ToPILImage()(img2))

    with torch.no_grad():
        sim, _ = model(tensor1.unsqueeze(0).to(device),
                       tensor2.unsqueeze(0).to(device))
        bce = criterion(sim.squeeze(), torch.tensor(label,
                                                       dtype=torch.float32,
                                                       device=device))
        print(f"Similarity (sigmoid‑scaled distance) : {sim.item():.4f}")
        print(f"BCE loss on this random pair      : {bce.item():.4f}")


def compare_average_bce(untrained_model=None, fine_tuned_model=model):
    # Compute average BCE across the full dataset with an untrained copy if needed
    avg_finetuned = evaluate(fine_tuned_model,
                             full_loader, device)

    if untrained_model is None:
        print("🔎 Average BCE on entire dataset (fine‑tuned model): "
              f"{avg_finetuned:.4f}")
    else:
        avg_untrained = evaluate(untrained_model,
                                 full_loader, device)
        print(f"Average BCE – untrained: {avg_untrained:.4f}  |  fine‑tuned: {avg_finetuned:.4f}")

