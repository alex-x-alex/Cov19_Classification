import torch


def train(model, data_loader, optimizer, criterion, epochs, device):
    train_loss = []
    for epoch in range(epochs):
        running_loss = 0.0
        model.train()
        for i, (img, label) in enumerate(data_loader, 0):
            img = img.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (i + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}, Batch {i + 1}, Batch-Loss: {loss.item()}")

        epoch_loss = running_loss / len(data_loader)
        print(f"-- Epoch {epoch + 1}, Epoch-Loss: {epoch_loss} --")
        train_loss.append(epoch_loss)
    return model, train_loss
