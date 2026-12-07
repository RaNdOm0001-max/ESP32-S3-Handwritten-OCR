"""CRNN architecture shared by the CRNN training and evaluation scripts."""

from torch import nn


class CRNN(nn.Module):
    def __init__(self, number_of_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.rnn = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
        )
        self.classifier = nn.Linear(256, number_of_classes)

    def forward(self, images):
        features = self.cnn(images).mean(dim=2).permute(2, 0, 1)
        sequence, _ = self.rnn(features)
        return self.classifier(sequence)
