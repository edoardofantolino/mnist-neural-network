import sys
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision import transforms

import torch
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch.nn as nn

from sklearn.metrics import confusion_matrix

# print(sys.version)
# print(sys.executable)

# l_array = np.array([[1,2,3],[4,5,6],[7,8,9]])

# print(l_array)
# print(l_array.shape)
# print(l_array.dtype)


# # 0 -> black
# # 255 -> white
# mnist_one = np.array(
#     [[255, 255, 0, 255, 255],
#     [255,   0, 0, 255, 255],
#     [  0, 255, 0, 255, 255],
#     [255, 255, 0, 255, 255],
#     [255, 255, 0, 255, 255]])


# plt.imshow(mnist_one, cmap="gray", vmin=0, vmax=255)
# plt.show()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform = transforms.ToTensor()
)

train_dataset, val_dataset = random_split(
    train_dataset,
    [50000, 10000]
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform = transforms.ToTensor()
)

print(len(train_dataset))
print(len(val_dataset))
print(len(test_dataset))


# image, label = train_dataset[0]

# print(type(image))
# print(type(label))
# print(image)
# print(label)

# flat_image = torch.flatten(image)
# print(image.shape)
# print(flat_image.shape)

# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()


# ----------------------------------------------------
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

images, labels = next(iter(train_loader))

# print(images.shape)
# print(labels.shape)

# plt.imshow(images[0].squeeze(), cmap="gray")
# plt.title(f"Label: {labels[0]}")
# plt.show()


class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()

        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()

        self.output = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)

        x = self.layer1(x)
        x = self.relu1(x)

        x = self.layer2(x)
        x = self.relu2(x)

        x = self.output(x)

        return x


model = MNISTModel()
print(model)

# images, labels = next(iter(train_loader))

# output = model(images)

# # print(output.shape)
# # print(output)
# predicted = torch.argmax(output, dim=1)
# print(predicted)
# print(labels)

# # print(output[0])
# # print(output[1])
# # print(output[2])

# loss_fn = nn.CrossEntropyLoss()
# loss = loss_fn(output, labels)
# print("First loss", loss)

# loss.backward()

# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr=0.001
# )

# optimizer.step()
# optimizer.zero_grad()


# print("\n\n Second iteration")
# output = model(images)
# predicted = torch.argmax(output, dim=1)
# # print(predicted)
# # print(labels)
# loss = loss_fn(output, labels)
# print("Second loss", loss)

# loss.backward()
# optimizer.step()
# optimizer.zero_grad()


# print("\n\n Third iteration")
# output = model(images)
# predicted = torch.argmax(output, dim=1)
# # print(predicted)
# # print(labels)
# loss = loss_fn(output, labels)
# print("Third loss", loss)


epochs = 5

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_fn = nn.CrossEntropyLoss()




for epoch in range(epochs):

    model.train()

    avg_epoch_loss = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        output = model(images)

        loss = loss_fn(output, labels)

        loss.backward()

        optimizer.step()

        avg_epoch_loss += loss

    
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        correct = 0
        total = 0

        for images, labels in val_loader:
            output = model(images)
            loss = loss_fn(output, labels)

            val_loss += loss.item()

            predicted = torch.argmax(output, dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_epoch_loss /= len(train_loader)
    val_loss /= len(val_loader)
    accuracy = correct / total
    
    print(f"Epoch {epoch + 1}, Avg Epoch Loss: {avg_epoch_loss.item():.4f}, Val Loss {val_loss:.4f}, Val Acc {accuracy:.4f}")




model.eval()

correct = 0
total = 0

wrong_images = []
wrong_labels = []
wrong_predictions = []

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)

        predicted = torch.argmax(output, dim=1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        all_labels.extend(labels.tolist())
        all_predictions.extend(predicted.tolist())

        for i in range(len(labels)):
            if predicted[i] != labels[i]:
                wrong_images.append(images[i])
                wrong_labels.append(labels[i].item())
                wrong_predictions.append(predicted[i].item())

accuracy = correct / total

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Wrong predictions: {len(wrong_images)}")

# plt.imshow(wrong_images[0].squeeze(), cmap="gray")
# plt.title(
#     f"Real: {wrong_labels[0]} | Predicted: {wrong_predictions[0]}"
# )
# plt.show()



fig, axes = plt.subplots(5, 5, figsize=(10, 10))

for i, ax in enumerate(axes.flat):
    ax.imshow(wrong_images[i].squeeze(), cmap="gray")
    ax.set_title(
        f"Real: {wrong_labels[i]} | Pred: {wrong_predictions[i]}"
    )
    ax.axis("off")

plt.tight_layout()
plt.show()

cm = confusion_matrix(
    all_labels,
    all_predictions
)

cm_normalized = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

print(cm)
print(cm_normalized)

plt.figure(figsize=(8, 8))

plt.imshow(cm_normalized)

plt.xlabel("Predicted")
plt.ylabel("Real")
plt.title("Normalized Confusion Matrix")

plt.colorbar()

plt.xticks(range(10))
plt.yticks(range(10))

for i in range(10):
    for j in range(10):
        plt.text(
            j,
            i,
            f"{cm_normalized[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.show()