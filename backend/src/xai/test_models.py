"""Pre-built test model classes for pickle serialisation.

These classes exist so pickle.dump() can store the model definition
inside .pkl files, and pickle.load() can find the class when
restoring from any context within this project.

Usage in tests / generation scripts:
    from src.xai.test_models import TinyCNN
    model = TinyCNN()
    ...
"""

import torch.nn as nn
import torch.nn.functional as F


class TinyCNN(nn.Module):
    """Minimal CNN for 32x32 RGB images, N output classes.

    Used as a test image classifier across XAI tests and the
    M3 manual E2E validation.
    """

    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, n_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)
