import torchvision.datasets as datasets

datasets.CIFAR10(
    root="/anvil/scratch/x-ekisor/cs_480_project/data",
    train=True,
    download=True
)

datasets.CIFAR10(
    root="/anvil/scratch/x-ekisor/cs_480_project/data",
    train=False,
    download=True
)



