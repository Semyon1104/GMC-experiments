from common import MINI_RESNET, MINI_RESNET_WEIGHTS
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity          # residual: Add с двумя входами
        out = self.relu(out)
        return out

class MiniResNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)  # 1x16x16 -> 8x16x16
        self.bn_stem = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace=False)
        self.block = ResidualBlock(8)
        self.pool = nn.AdaptiveAvgPool2d(1)   # 8x16x16 -> 8x1x1
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8, num_classes)   # MatMul + Add (bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.block(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

def main():
    model = MiniResNet(num_classes=10)
    model.eval()   # критично: BN и Dropout в inference-режиме

    dummy = torch.randn(1, 1, 16, 16)   # batch=1, 1 канал, 16x16
    torch.onnx.export(
        model,
        dummy,
        MINI_RESNET,
        opset_version=13,
        input_names=["x"],
        output_names=["y"],
        do_constant_folding=False,   # важно: хотим сами делать constant folding
        dynamic_axes=None,           # статические формы
        dynamo=False,
    )
    torch.save(model.state_dict(), MINI_RESNET_WEIGHTS)
    print("Saved mini_resnet.onnx")


if __name__ == "__main__":
    main()
