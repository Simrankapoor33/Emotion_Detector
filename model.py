import torch.nn as nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
    )


class EmotionCNN(nn.Module):
    """Small CNN for 48x48 grayscale faces. 48 -> 24 -> 12 -> 6 after 3 blocks."""

    def __init__(self, num_classes=7):
        super().__init__()
        self.block1 = conv_block(1, 32)     # early layer: edges, simple strokes
        self.block2 = conv_block(32, 64)    # mid layer: face parts (eyes, mouth corners)
        self.block3 = conv_block(64, 128)   # deeper layer: combinations of parts
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)