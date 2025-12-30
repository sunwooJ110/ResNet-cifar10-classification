import torch
import torch.nn as nn
import yaml

from models.resnet import resnet18_cifar
from data.cifar10 import get_cifar10_dataloaders
from train import train_one_epoch
from eval import evaluate


def main():
    # config 로드
    with open("configs/scratch.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() and cfg["device"]["use_cuda"] else "cpu"

    # seed
    torch.manual_seed(cfg["device"]["seed"])

    # data
    train_loader, test_loader = get_cifar10_dataloaders(
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["device"]["num_workers"]
    )

    # model (from scratch)
    model = resnet18_cifar(num_classes=cfg["model"]["num_classes"]).to(device)

    # loss / optimizer / scheduler
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["train"]["lr"],
        momentum=cfg["train"]["momentum"],
        weight_decay=cfg["train"]["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["scheduler"]["milestones"],
        gamma=cfg["scheduler"]["gamma"]
    )

    # training loop
    best_acc = 0.0
    best_epoch = 0

    epochs = cfg["train"]["epochs"]
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1

        print(
            f"[Epoch {epoch+1:03d}/{epochs}] "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}%"
        )
    
    print(
    f"\nBest Test Accuracy (Scratch): "
    f"{best_acc:.2f}% @ Epoch {best_epoch}"
)

    print(f"\nFinal Test Accuracy (Scratch): {test_acc:.2f}%")


if __name__ == "__main__":
    main()
