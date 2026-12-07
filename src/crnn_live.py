"""Optional local CRNN comparison using the project's existing checkpoint."""

from pathlib import Path
from time import perf_counter


class CRNNRunner:
    def __init__(self, checkpoint_path):
        import torch
        from torch import nn

        class CRNN(nn.Module):
            def __init__(self, classes):
                super().__init__()
                self.cnn = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                    nn.Conv2d(128, 128, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                )
                self.rnn = nn.LSTM(
                    input_size=128, hidden_size=128, num_layers=2, bidirectional=True
                )
                self.classifier = nn.Linear(256, classes)

            def forward(self, image):
                features = self.cnn(image).mean(dim=2).permute(2, 0, 1)
                sequence, _ = self.rnn(features)
                return self.classifier(sequence)

        self.torch = torch
        self.path = Path(checkpoint_path)
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        self.characters = list(checkpoint["characters"])
        self.height = int(checkpoint["image_height"])
        self.width = int(checkpoint["image_width"])
        self.model = CRNN(len(self.characters) + 1)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def recognize(self, image_path):
        import numpy as np
        from PIL import Image, ImageOps

        started = perf_counter()
        with Image.open(image_path) as source:
            image = ImageOps.autocontrast(source.convert("L"))
        scaled_width = round(image.width * self.height / max(image.height, 1))
        scaled_width = min(self.width, max(16, scaled_width))
        image = image.resize((scaled_width, self.height), Image.Resampling.LANCZOS)
        canvas = np.zeros((self.height, self.width), dtype=np.float32)
        canvas[:, :scaled_width] = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
        tensor = self.torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)
        with self.torch.inference_mode():
            logits = self.model(tensor)
        indexes = self.torch.argmax(logits[:, 0, :], dim=1).tolist()
        result = []
        previous = -1
        for index in indexes:
            if index != 0 and index != previous:
                result.append(self.characters[index - 1])
            previous = index
        return "".join(result), round((perf_counter() - started) * 1000)
