from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor()
])


def data_loader(path, batch_size=32, shuffle=True):
    dataset = ImageFolder(root=path, transform=transform)
    datalaoder = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return datalaoder
