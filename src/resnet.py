import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = stride != 1 or in_channels != out_channels
        self.padding = out_channels - in_channels

    def shortcut(self, images):
        if not self.downsample:
            return images

        before = self.padding // 2
        halved = images[:, :, ::2, ::2]

        return F.pad(halved, (0, 0, 0, 0, before, self.padding - before))

    def forward(self, images):
        features = F.relu(self.bn1(self.conv1(images)))
        features = self.bn2(self.conv2(features))

        return F.relu(features + self.shortcut(images))


class CifarResNet(nn.Module):
    def __init__(self, depth=20, num_classes=10):
        super().__init__()

        if (depth - 2) % 6:
            raise ValueError("The depth must be 6n + 2, such as 20, 32, 56 or 110.")

        blocks = (depth - 2) // 6
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        layers, in_channels = [], 16

        for out_channels, stride in ((16, 1), (32, 2), (64, 2)):
            for index in range(blocks):
                layers.append(BasicBlock(in_channels, out_channels, stride if index == 0 else 1))
                in_channels = out_channels

        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)
        self.initialise()

    def initialise(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images):
        features = F.relu(self.bn(self.conv(images)))
        features = F.adaptive_avg_pool2d(self.layers(features), 1)

        return self.fc(features.flatten(1))
