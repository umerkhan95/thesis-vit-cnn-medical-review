"""
Local pipeline chunk test.

Purpose: Verify the full thesis pipeline (data load -> model -> train -> eval)
runs end-to-end on a tiny chunk before scaling to the real TB dataset.

Dataset used here: PneumoniaMNIST (chest X-ray, binary, 5856 imgs, ~50 MB).
Same modality as Shenzhen TB CXR. Pipeline transfers 1:1.

To swap to real TB dataset later:
  Replace the medmnist DataClass block with an ImageFolder pointing at
  data/{train,val,test}/{TB,Normal}/ once Shenzhen + Montgomery are downloaded.

Chunk size: 200 train images, 50 val images, 50 test images.
Epochs: 2 (just enough to prove model learns).
Model: ResNet-18 ImageNet-pretrained, fine-tune classification head.
Hardware: Apple MPS (or CPU fallback).
Expected runtime: 2-3 minutes on M-series Mac.
"""
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score, accuracy_score
from medmnist import PneumoniaMNIST, INFO
from torchvision import transforms
import timm

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f'Device: {DEVICE}')

CHUNK_TRAIN = 200
CHUNK_VAL = 50
CHUNK_TEST = 50
EPOCHS = 2
BATCH = 16
LR = 1e-4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print('\n=== STEP 1: Download PneumoniaMNIST (chest X-ray, binary) ===')
info = INFO['pneumoniamnist']
print(f"Task: {info['task']}, classes: {info['label']}")
print(f"Full size: train={info['n_samples']['train']}, "
      f"val={info['n_samples']['val']}, test={info['n_samples']['test']}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Use size=224 to match ImageNet-pretrained models
train_ds_full = PneumoniaMNIST(split='train', transform=transform, download=True, size=224)
val_ds_full = PneumoniaMNIST(split='val', transform=transform, download=True, size=224)
test_ds_full = PneumoniaMNIST(split='test', transform=transform, download=True, size=224)

train_ds = Subset(train_ds_full, range(min(CHUNK_TRAIN, len(train_ds_full))))
val_ds = Subset(val_ds_full, range(min(CHUNK_VAL, len(val_ds_full))))
test_ds = Subset(test_ds_full, range(min(CHUNK_TEST, len(test_ds_full))))
print(f'Chunked: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}')

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)

# Class balance check on chunk
train_labels = [int(train_ds_full[i][1].item()) for i in range(len(train_ds))]
val_labels = [int(val_ds_full[i][1].item()) for i in range(len(val_ds))]
test_labels = [int(test_ds_full[i][1].item()) for i in range(len(test_ds))]
print(f'Train class balance: 0={train_labels.count(0)}, 1={train_labels.count(1)}')
print(f'Val   class balance: 0={val_labels.count(0)}, 1={val_labels.count(1)}')
print(f'Test  class balance: 0={test_labels.count(0)}, 1={test_labels.count(1)}')

print('\n=== STEP 2: Load ResNet-18 (ImageNet pretrained) ===')
model = timm.create_model('resnet18', pretrained=True, num_classes=2)
model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f'Model: ResNet-18, params: {n_params/1e6:.2f}M')

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print('\n=== STEP 3: Train (2 epochs on chunk) ===')
start = time.time()
for epoch in range(EPOCHS):
    model.train()
    losses = []
    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.squeeze().long().to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Quick val
    model.eval()
    val_probs, val_targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            probs = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            val_probs.extend(probs.tolist())
            val_targets.extend(y.squeeze().long().cpu().numpy().tolist())
    val_auc = roc_auc_score(val_targets, val_probs) if len(set(val_targets)) > 1 else float('nan')
    print(f'Epoch {epoch+1}/{EPOCHS} | train_loss={np.mean(losses):.4f} | val_auc={val_auc:.4f}')

train_time = time.time() - start
print(f'Training time: {train_time:.1f}s')

print('\n=== STEP 4: Test set evaluation ===')
model.eval()
test_probs, test_targets, test_preds = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        test_probs.extend(probs.tolist())
        test_preds.extend(preds.tolist())
        test_targets.extend(y.squeeze().long().cpu().numpy().tolist())

test_auc = roc_auc_score(test_targets, test_probs) if len(set(test_targets)) > 1 else float('nan')
test_acc = accuracy_score(test_targets, test_preds)
print(f'Test AUC: {test_auc:.4f}')
print(f'Test ACC: {test_acc:.4f}')

print('\n=== STEP 5: Sanity outputs ===')
print(f'First 5 test probs: {[f"{p:.3f}" for p in test_probs[:5]]}')
print(f'First 5 test preds: {test_preds[:5]}')
print(f'First 5 test true : {test_targets[:5]}')

print('\n=== PIPELINE TEST: PASSED ===')
print('Pipeline works end-to-end. Next steps:')
print('  1. Download Shenzhen TB dataset (3.7 GB)')
print('  2. Swap PneumoniaMNIST -> ImageFolder(data/train, transform=...)')
print('  3. Scale CHUNK_TRAIN to full size, EPOCHS to 50')
print('  4. Run all 9 models per thesis Chapter 10 protocol')
