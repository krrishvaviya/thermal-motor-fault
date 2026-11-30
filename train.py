import json, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using:', device)

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), norm])
tf_eval = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(), norm])

train_ds = datasets.ImageFolder('dataset/train', tf_train)
val_ds = datasets.ImageFolder('dataset/val', tf_eval)
train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=16)
classes = train_ds.classes
print('Classes:', classes)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

best = 0
for epoch in range(10):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    acc = correct / total
    print(f'Epoch {epoch + 1}: val accuracy {acc:.3f}')
    if acc > best:
        best = acc
        torch.save(model.state_dict(), 'model.pth')
        json.dump(classes, open('classes.json', 'w'))
print('Best val accuracy:', best)