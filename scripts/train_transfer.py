import torch
import torch.nn as nn
import yaml
from torchvision.models import resnet18

from data.cifar10 import get_cifar10_dataloaders
from train import train_one_epoch
from eval import evaluate


def main():
    # config 로드
    with open("configs/transfer.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() and cfg["device"]["use_cuda"] else "cpu"

    torch.manual_seed(cfg["device"]["seed"])

    # data
    train_loader, test_loader = get_cifar10_dataloaders(
        batch_size=128,
        num_workers=cfg["device"]["num_workers"]
    )

    # pretrained ResNet-18
    model = resnet18(weights="IMAGENET1K_V1")

    # CIFAR-10용 수정
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, cfg["model"]["num_classes"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()


    # Stage 1: feature extraction
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=cfg["train"]["stage1"]["lr"]
    )

    print("Stage 1: Training classifier only")
    for epoch in range(cfg["train"]["stage1"]["epochs"]):
        _, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        _, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        print(
            f"[Stage1 Epoch {epoch+1}] "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}%"
        )

    # Stage 2: fine-tuning
    for p in model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["train"]["stage2"]["lr"],
        momentum=cfg["train"]["stage2"]["momentum"],
        weight_decay=cfg["train"]["stage2"]["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["scheduler"]["t_max"]
    )

    print("\nStage 2: Fine-tuning entire network")
    for epoch in range(cfg["train"]["stage2"]["epochs"]):
        _, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        _, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        scheduler.step()

        print(
            f"[Stage2 Epoch {epoch+1}] "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Acc: {test_acc:.2f}%"
        )

    print(f"\nFinal Test Accuracy (Transfer): {test_acc:.2f}%")


if __name__ == "__main__":
    main()
