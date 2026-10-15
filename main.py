from data_loader import data_loader
from resnet34 import ResNet34
from model_train import train
import torch.nn as nn
import torch.optim as optim
import torch

if __name__ == '__main__':
    model = ResNet34()
    momentum = .9
    learning_rate = .1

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

    model_trained = train(model=model, data_loader=train_dataloader, criterion=criterion, optimizer=optimizer, epoch=1, device=device)

    torch.save(obj=model_trained.state_dict(), f=f"./model_weights/rn34_{learning_rate}_{momentum}.pth")
