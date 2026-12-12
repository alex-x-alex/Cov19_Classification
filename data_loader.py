from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from dotenv import find_dotenv, load_dotenv
import glob
import os

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def data_loader(path, batch_size=32):
    splits_paths = {"train": "", "test": ""}
    for split in list(splits_paths.keys()):
        splits_paths[split] = os.path.join(path, split)
        # ToDo: exclude ".DS_STORE"

    train_dataset = ImageFolder(root=splits_paths["train"], transform=train_transform)
    test_dataset = ImageFolder(root=splits_paths["test"], transform=test_transform)

    train_dl = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Dataloader sizes:\nTrain: {len(train_dl)} batches a {batch_size} examples\nTest: {len(test_dl)} batches a {batch_size} examples\n")

    return train_dl, test_dl


if __name__ == '__main__':
    env_path = find_dotenv()
    load_dotenv(env_path)
    data_path = os.getenv("DATA_PATH_SPLIT")
    train_dataloader, test_dataloader = data_loader(
        path=data_path,
        batch_size=256
    )
