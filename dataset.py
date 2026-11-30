from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from torchvision.transforms import Lambda
import torchvision.transforms
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from pathlib import Path

def make_dataloader(train=True, batch_size=64, *, class_name="automobile"):
    transform = torchvision.transforms.Compose([
        ToTensor(),
        Lambda(lambda x: x * 2.0 - 1.0),
    ])
    dataset = CIFAR10(root="data", train=train, download=True, transform=transform)
    class_id = dataset.class_to_idx[class_name]
    indices = [index for index, label in enumerate(dataset.targets) if label == class_id]
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=train)

if __name__ == "__main__":
    loader = make_dataloader()
    dataset = loader.dataset
    image, label = dataset[0]
    print(len(dataset), image.shape, dataset.dataset.classes[label])
    print(image.min(), image.max())
    images, labels = next(iter(loader))
    print(len(loader), images.shape, labels.shape)
    output_path = Path("outputs") / "raw.png"
    output_path.parent.mkdir(exist_ok=True)
    save_image(images, output_path)
