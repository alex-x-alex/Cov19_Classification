import torch


def train(model, data_loader, optimizer, criterion, epoch, device):
    train_loss = []
    for epoch in range(epoch):
        running_loss = 0.0
        for i, (img, label) in enumerate(data_loader, 0):
            img = img.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if i % 10 == 0:
                print(f"Epoch {epoch + 1}, Batch {i + 1}, Loss: {running_loss / 100}")

            running_loss = 0.0

        train_loss.append(running_loss / len(data_loader))
    return model, train_loss