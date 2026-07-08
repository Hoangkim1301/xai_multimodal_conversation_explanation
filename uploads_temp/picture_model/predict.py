import torch
import torchvision.transforms as transforms
from PIL import Image
model = torch.jit.load("mnist_model_scripted.pt")
model.eval()


preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

img    = Image.open("mnist_digit_0.png")
tensor = preprocess(img).unsqueeze(0) 
with torch.no_grad():
    pred = model(tensor).argmax(dim=1).item()
print(f"Predicted digit: {pred}")