
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")          # save figures, don't block the script with windows
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report

from model import EmotionCNN

DATA_DIR = "archive (1)"
EPOCHS = 30
BATCH = 64
LR = 1e-3
SEED = 42


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            n += len(y)
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())
    return (total_loss / n, correct / n,
            torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy())


def plot_curves(history):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.close()


def plot_confusion(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)   # each row = true class, sums to 1
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm_norm[i, j]*100:.0f}%", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()


def plot_first_layer_filters(model):
    w = model.block1[0].weight.detach().cpu().numpy()   # (32, 1, 3, 3)
    fig, axes = plt.subplots(4, 8, figsize=(10, 5.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(w[i, 0], cmap="gray")
        ax.axis("off")
    fig.suptitle("First conv layer: 32 learned 3x3 filters (edge / stroke detectors)")
    plt.tight_layout()
    plt.savefig("first_layer_filters.png", dpi=150)
    plt.close()


def plot_feature_maps(model, image, device):
    model.eval()
    with torch.no_grad():
        x = image.unsqueeze(0).to(device)
        f1 = model.block1(x)
        f2 = model.block2(f1)
        f3 = model.block3(f2)
    stages = [("Input", image[0].numpy(), None),
              ("Block 1 (early)", f1[0].cpu().numpy(), 8),
              ("Block 2 (middle)", f2[0].cpu().numpy(), 8),
              ("Block 3 (deep)", f3[0].cpu().numpy(), 8)]
    fig, axes = plt.subplots(4, 9, figsize=(13, 6.5))
    for r, (name, fm, k) in enumerate(stages):
        if k is None:
            axes[r, 0].imshow(fm, cmap="gray")
            for c in range(1, 9):
                axes[r, c].axis("off")
        else:
            axes[r, 0].axis("off")
            for c in range(k):
                axes[r, c + 1].imshow(fm[c], cmap="viridis")
                axes[r, c + 1].axis("off")
        axes[r, 0].set_title(name, fontsize=9, loc="left")
        axes[r, 0].axis("off") if k is not None else axes[r, 0].set_xticks([])
    plt.tight_layout()
    plt.savefig("feature_maps.png", dpi=150)
    plt.close()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    norm = transforms.Normalize((0.5,), (0.5,))
    train_tf = transforms.Compose([
        transforms.Grayscale(1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Grayscale(1), transforms.ToTensor(), norm])

    # Same folder, two transforms: augmentation for training, none for validation
    train_aug = datasets.ImageFolder(f"{DATA_DIR}/train", train_tf)
    train_clean = datasets.ImageFolder(f"{DATA_DIR}/train", eval_tf)
    test_ds = datasets.ImageFolder(f"{DATA_DIR}/test", eval_tf)
    classes = train_aug.classes
    print("Classes:", classes)
    print("Train images:", len(train_aug), "| Test images:", len(test_ds))

    # 10% of train held out as validation (model selection happens here, not on test)
    idx = np.random.permutation(len(train_aug))
    n_val = int(0.1 * len(idx))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    train_loader = DataLoader(Subset(train_aug, tr_idx), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(Subset(train_clean, val_idx), batch_size=BATCH)
    test_loader = DataLoader(test_ds, batch_size=BATCH)

    model = EmotionCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        tl, ta, _, _ = run_epoch(model, train_loader, device, criterion, optimizer)
        vl, va, _, _ = run_epoch(model, val_loader, device, criterion)
        scheduler.step(vl)
        for k, v in zip(history, (tl, vl, ta, va)):
            history[k].append(v)
        flag = ""
        if va > best_val:
            best_val = va
            torch.save({"state_dict": model.state_dict(), "classes": classes}, "emotion_cnn.pth")
            flag = "  <- saved"
        print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {tl:.3f} acc {ta:.3f} | "
              f"val loss {vl:.3f} acc {va:.3f}{flag}")

    plot_curves(history)

    # Final evaluation on the test set, once, with the best validation checkpoint
    ckpt = torch.load("emotion_cnn.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_acc, preds, labels = run_epoch(model, test_loader, device, criterion)
    print(f"\nTEST accuracy: {test_acc:.4f}")
    print(classification_report(labels, preds, target_names=classes, digits=3))

    plot_confusion(labels, preds, classes)
    plot_first_layer_filters(model)
    plot_feature_maps(model, test_ds[0][0], device)
    print("Saved: emotion_cnn.pth, training_curves.png, confusion_matrix.png, "
          "first_layer_filters.png, feature_maps.png")


if __name__ == "__main__":
    main()