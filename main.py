from data_loader import data_loader
from resnet34 import ResNet34
from model_train import train
import torch.nn as nn
import torch.optim as optim
import torch

if __name__ == '__main__':
    model = ResNet34()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model.to(device)
    else:
        device = torch.device("cpu")
        print("MPS is not available.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(momentum=.9, params=model.parameters(), lr=0.1)
    batch_size = 256

    train_dataloader, test_dataloader, val_dataloader = data_loader(
        path="xxx",
        batch_size=batch_size)

    m = train(model=model, data_loader=train_dataloader, criterion=criterion, optimizer=optimizer, epoch=20, device=device)
