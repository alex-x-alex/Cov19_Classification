from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def data_loader(path, batch_size=32, shuffle=True):
    dataset = ImageFolder(root=path)
    datalaoder = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return datalaoder