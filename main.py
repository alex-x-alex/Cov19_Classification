from data_loader import data_loader
import torch.nn as nn
import torch.optim as optim
from resnet34 import ResNet34
from model_train import train

model = ResNet34()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(momentum=.9, params=model.parameters())
batch_size = 256

data_loader = data_loader(
    path="/Users/xxx/Documents/C19_CTs",
    batch_size=batch_size
)

m = train(model=model, data_loader=data_loader, criterion=criterion, optimizer=optimizer, epoch=20)