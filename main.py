from data_loader import data_loader
from resnet34 import ResNet34
from model_train import train
import torch.nn as nn
import torch.optim as optim
import torch
import os

if __name__ == '__main__':
    model = ResNet34()
    momentum = .9
    learning_rate = .1
    epochs = 10
    model_name = f"rn34_{learning_rate}_{momentum}"
    model_save_path = f"./model_weights/{model_name}.pth"
    model_losses_path = f"./model_weights/model_losses/{model_name}_losses.txt"

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model.to(device)
    else:
        device = torch.device("cpu")
        print("MPS is not available.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(momentum=momentum, params=model.parameters(), lr=learning_rate)
    batch_size = 32

    train_dataloader, test_dataloader, val_dataloader = data_loader(
        path="xxx",
        batch_size=batch_size)

    model_trained, losses = train(model=model, data_loader=train_dataloader, criterion=criterion, optimizer=optimizer,
                                  epochs=epochs, device=device)

    # Save
    os.makedirs(name=os.path.dirname(model_losses_path), exist_ok=True)
    torch.save(obj=model_trained.state_dict(), f=model_save_path)
    with open(file=model_losses_path, mode="w") as f:
        for loss in losses:
            f.write(f"{loss}\n")
