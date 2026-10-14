from data_loader import data_loader
import torch.nn as nn
import torch.optim as optim
from resnet34 import ResNet34
from model_train import train


if __name__ == '__main__':
    model = ResNet34()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(momentum=.9, params=model.parameters())
    batch_size = 256

    train_dataloader, test_dataloader, val_dataloader = data_loader(path="xxx",
                                                                    batch_size=batch_size)

    m = train(model=model, data_loader=train_dataloader, criterion=criterion, optimizer=optimizer, epoch=20)