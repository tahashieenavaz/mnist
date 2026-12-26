# One-file MNIST Boilerplate

MNIST-family PyTorch boilerplate for quick deep learning idea test. 

The following sections exist for people who want to use `Google Colab` or similar notebooks services.

## Imports

```py
import torch
import numpy
import pandas
import torchvision
```

## Dataset

```py
class Data:
    def __init__(self):
        self.dataset = None

    def set_dataset(self, dataset, shuffle=True, batch_size = 128):
        self.dataset = dataset
        self.dataloader = torch.utils.data.DataLoader(self.dataset, batch_size = batch_size, shuffle=shuffle)

class MNISTData(Data):
    def __init__(self):
        from torchvision.transforms import v2
        self.transforms = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

class MNISTTrainData(MNISTData):
    def __init__(self):
        super().__init__()
        self.set_dataset(torchvision.datasets.KMNIST(root=".", download=True, train=True, transform=self.transforms))

class MNISTValidationData(MNISTData):
    def __init__(self):
        super().__init__()
        self.set_dataset(torchvision.datasets.KMNIST(root=".", download=True, train=False, transform=self.transforms))
```

## Modules

```py
class Data:
    def __init__(self):
        self.dataset = None

    def set_dataset(self, dataset, shuffle=True, batch_size = 128):
        self.dataset = dataset
        self.dataloader = torch.utils.data.DataLoader(self.dataset, batch_size = batch_size, shuffle=shuffle)

class MNISTData(Data):
    def __init__(self):
        from torchvision.transforms import v2
        self.transforms = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

class MNISTTrainData(MNISTData):
    def __init__(self):
        super().__init__()
        self.set_dataset(torchvision.datasets.KMNIST(root=".", download=True, train=True, transform=self.transforms))
```

## Main

```py
epochs = 20
lr = 1e-4
weight_decay = lr / 10
verbose = True

device = "cuda" if torch.cuda.is_available() else "cpu"
train = MNISTTrainData()
validation = MNISTValidationData()

model = MNISTModel()
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    for x, y in train.dataloader:
        x, y = x.to(device), y.to(device)
        x = x.flatten(1)
        optimizer.zero_grad()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    epoch_loss /= len(train.dataloader)

    if verbose:
        print(f"epoch {epoch + 1}, loss: {epoch_loss}")

print(f"final test accuracy: {eval(model)}")
```
