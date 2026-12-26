import torch
import numpy
import pandas
import torchvision

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = MNISTTrainData()
    validation = MNISTValidationData()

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

class AcitavedLinear(torch.nn.Seqeuntial):
    def __init__(self, input_dimension, output_dimension):
        super().__init__(
            torch.nn.Linear(input_dimension, output_dimension),
            torch.nn.SiLU()
        )

class MNISTModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        dim = 32
        self.stream = torch.nn.Sequential(
            ActivatedLinear(28 ** 2, dim),
            ActivatedLinear(dim, dim),
            ActivatedLinear(dim, dim),
            torch.nn.Linear(dim, 10)
        )
    def forward(self, x):
        return self.stream(x)
