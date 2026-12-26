import torch
import numpy
import pandas
import torchvision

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
