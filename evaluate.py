import json, torch, torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report

device = 'cuda' if torch.cuda.is_available() else 'cpu'
classes = json.load(open('classes.json'))
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])
test_ds = datasets.ImageFolder('dataset/test', tf)
test_dl = DataLoader(test_ds, batch_size=16)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load('model.pth', map_location=device))
model = model.to(device).eval()

preds, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        out = model(x.to(device)).argmax(1).cpu()
        preds += out.tolist()
        labels += y.tolist()

print(classification_report(labels, preds, target_names=classes))
cm = confusion_matrix(labels, preds)
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xticks(range(len(classes)), classes)
plt.yticks(range(len(classes)), classes)
plt.xlabel('Predicted')
plt.ylabel('Actual')
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha='center', va='center')
plt.savefig('confusion_matrix.png')
plt.show()