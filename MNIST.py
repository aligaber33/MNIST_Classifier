import torch
import torch.nn as nn
from mpmath.identification import transforms
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class MNISTClassifier(nn.Module):
    def __init__(self):
        super(MNISTClassifier, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.maxpool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.20)

        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)

        x = self.maxpool(x)
        x = self.dropout(x)


        x = x.view(-1, 64 * 7 *7)

        x = self.f1(x)
        x = nn.functional.relu(x)
        x = self.f2(x)

        return x

if __name__ == "__main__":
    batch_size = 64
    lr = 0.001
    epochs = 5

    print("starting")

    transform = transforms.ToTensor()

    train = datasets.MNIST(train=True, transform=transform, root=r"D:\aligaber\datasets\MNIST\train", download=True)
    test = datasets.MNIST(train=False, transform=transform, root=r"D:\aligaber\datasets\MNIST\test", download=True)

    train_loader = DataLoader(dataset=train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test, batch_size=batch_size, shuffle=False)



    model = MNISTClassifier()
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr= lr)

    print(f"start training on cpu with {epochs} Epoch")

    model.train()
    for epoch in range(0, epochs):
        total_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()


        #============================
        #============================

        model.eval()
        test_loss = 0
        correct = 0

        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader)
        accuracy = 100. * correct / len(test_loader.dataset)

        print(f"\n📢 Epoch {epoch} Summary:")
        print(f"Average Test Loss: {test_loss:.4f} | Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n" + "-" * 50)