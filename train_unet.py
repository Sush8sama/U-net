import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import numpy as np
import time
import os
import matplotlib.pyplot as plt
from model import SimpleCNN

def make_mask(img_tensor, thresh=0.1):
    # img_tensor shape: [1, H, W], values in [0,1]
    return (img_tensor > thresh).float() 

class MNISTSegmentation(Dataset):
    def __init__(self, root, train=True, transform=None, download=True, mask_thresh=0.1):
        self.mnist = datasets.MNIST(root=root, train=train, download=download, transform=transform)
        self.mask_thresh = mask_thresh

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        img, _ = self.mnist[idx]  # img is a tensor [1,H,W] because of transform below
        mask = make_mask(img, self.mask_thresh)
        return img, mask
    

EPS = 1e-7
def classification_accuracy(pred_logits, target_labels):
    # Get the predicted class by finding the index of the maximum logit
    pred_labels = torch.argmax(pred_logits, dim=1)
    correct = (pred_labels == target_labels).float()
    accuracy = correct.mean()
    return accuracy.item()

# -------------------------
# Training / validation loops
# -------------------------
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_accuracy = 0.0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        # Forward pass
        preds = model(imgs)
        loss = criterion(preds, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        running_accuracy += classification_accuracy(preds.detach().cpu(), labels.detach().cpu()) * imgs.size(0)

    n = len(loader.dataset)
    return running_loss / n, running_accuracy / n

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_accuracy = 0.0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        preds = model(imgs)
        loss = criterion(preds, labels)

        running_loss += loss.item() * imgs.size(0)
        running_accuracy += classification_accuracy(preds.detach().cpu(), labels.detach().cpu()) * imgs.size(0)

    n = len(loader.dataset)
    return running_loss / n, running_accuracy / n

# -------------------------
# Main: prepare data, model, train
# -------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    root = "./data"
    bs = 128
    n_epochs = 8
    lr = 1e-3

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)) # MNIST specific normalization
    ])

    # Use the standard MNIST dataset for classification
    train_ds = datasets.MNIST(root=root, train=True, transform=transform, download=True)
    val_ds = datasets.MNIST(root=root, train=False, transform=transform, download=True)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    # Instantiate the CNN model
    model = SimpleCNN(num_classes=10).to(device)

    # Use CrossEntropyLoss for multi-class classification. [6, 11]
    # This loss function combines LogSoftmax and NLLLoss in one single class.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    save_path = "cnn_mnist_best.pth"

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        dt = time.time() - t0

        print(f"Epoch {epoch}/{n_epochs} - {dt:.1f}s")
        print(f"  Train loss {train_loss:.4f}  Accuracy {train_acc:.4f}")
        print(f"  Val   loss {val_loss:.4f}  Accuracy {val_acc:.4f}")

        # Checkpoint the best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'opt_state': optimizer.state_dict()},
                       save_path)
            print("  Saved best model.")

    print(f"Finished training. Best val Accuracy: {best_val_acc:.4f}")

    # Quick visual test on a few examples
    model.eval()
    imgs, labels = next(iter(val_loader))
    imgs_to_device = imgs.to(device)[:8]
    preds_logits = model(imgs_to_device)
    preds_labels = torch.argmax(preds_logits, dim=1).detach().cpu().numpy()

    fig, axs = plt.subplots(1, 8, figsize=(12, 2))
    for i in range(8):
        axs[i].imshow(imgs[i].squeeze(), cmap='gray')
        axs[i].set_title(f"Pred: {preds_labels[i]}\nTrue: {labels[i]}")
        axs[i].axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()