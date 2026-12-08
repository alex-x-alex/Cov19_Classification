from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor()
])


def data_loader(path, batch_size=32, shuffle=True, train_split=.8):
    dataset = ImageFolder(root=path, transform=transform)
    print(dataset.class_to_idx)

    train_size = int(len(dataset) * train_split)
    test_size = int((len(dataset) - train_size) / 2)
    val_size = len(dataset) - train_size - test_size

    train, test, val = random_split(dataset=dataset, lengths=[train_size, test_size, val_size])

    print(f"Dataset sizes:\nTrain: {len(train)}\nTest: {len(test)}\nVal: {len(val)}")
    train_dataloader = DataLoader(dataset=train,
                                  batch_size=batch_size,
                                  shuffle=shuffle)
    test_dataloader = DataLoader(dataset=test,
                                 batch_size=batch_size,
                                 shuffle=shuffle)
    val_dataloader = DataLoader(dataset=val,
                                batch_size=batch_size,
                                shuffle=shuffle)
    return train_dataloader, test_dataloader, val_dataloader


if __name__ == '__main__':
    train_dataloader, test_dataloader, val_dataloader = data_loader(
        path="xxx",
        batch_size=256
    )
