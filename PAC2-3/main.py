import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from pytorch_metric_learning import losses
import random

# ==================== НАСТРОЙКИ ====================
DATA_DIR = "EuroSAT_RGB"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print(f"GPU!")
IMG_SIZE = 64
BATCH_SIZE = 64
EMBED_SIZE = 128
EPOCHS = 20

# ==================== ЗАГРУЗКА ДАННЫХ ====================
transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

images, labels, classes = [], [], sorted(os.listdir(DATA_DIR))

# Создаем словарь: имя класса - номер
class_to_idx = {}
for i in range(len(classes)):
    class_name = classes[i]
    class_to_idx[class_name] = i

# Собираем все изображения и их метки
for cls in classes:
    cls_dir = os.path.join(DATA_DIR, cls)
    for fname in os.listdir(cls_dir):
        images.append(os.path.join(cls_dir, fname))
        labels.append(class_to_idx[cls])

# train/test
np.random.seed(42)
indices = np.random.permutation(len(images))
split = int(0.8 * len(images))
train_idx, test_idx = indices[:split], indices[split:]


# загрузчики
def load_data(indices):
    batch_images, batch_labels = [], []
    for idx in indices:
        img = Image.open(images[idx]).convert("RGB")
        batch_images.append(transform(img))
        batch_labels.append(labels[idx])
        if len(batch_images) == BATCH_SIZE:
            yield torch.stack(batch_images), torch.tensor(batch_labels)
            batch_images, batch_labels = [], []
    if batch_images:
        yield torch.stack(batch_images), torch.tensor(batch_labels)


# ==================== МОДЕЛЬ ====================
model = nn.Sequential(
    *list(models.resnet18(pretrained=True).children())[:-1],
    nn.Flatten(),
    nn.Linear(512, EMBED_SIZE),
).to(device)

# ==================== LOSS И ОПТИМИЗАТОР ====================
loss_fn = losses.ArcFaceLoss(
    num_classes=10, embedding_size=EMBED_SIZE, margin=28.6, scale=64
).to(device)
opt = optim.Adam(model.parameters(), lr=0.001)

# ==================== ОБУЧЕНИЕ ====================
print("Обучение")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    num_batches = 0

    for imgs, lbls in load_data(train_idx):
        imgs, lbls = imgs.to(device), lbls.to(device)

        opt.zero_grad()
        embeddings = model(imgs)
        loss = loss_fn(embeddings, lbls)
        loss.backward()
        opt.step()

        total_loss += loss.item()
        num_batches += 1

        # каждые 50 батчей
        if num_batches % 50 == 0:
            print(f"  Батч {num_batches}, текущий loss: {loss.item():.4f}")

    avg_loss = total_loss / num_batches
    print(f"Epoch {epoch + 1}/{EPOCHS} завершена, Avg Loss: {avg_loss:.4f}")

# ==================== T-SNE ====================
print("\nВизуализация t-SNE")
model.eval()
embeddings, test_labels = [], []
with torch.no_grad():
    for imgs, lbls in load_data(test_idx):
        embeddings.append(model(imgs.to(device)).cpu().numpy())
        test_labels.append(lbls.numpy())

embeddings = np.vstack(embeddings)
test_labels = np.concatenate(test_labels)

tsne = TSNE(n_components=2, random_state=42).fit_transform(embeddings)
plt.figure(figsize=(10, 8))
plt.scatter(tsne[:, 0], tsne[:, 1], c=test_labels, cmap="tab10", s=5)
plt.colorbar()
plt.title("t-SNE EuroSAT")
plt.savefig("tsne.png")
plt.show()

# ==================== ПАРЫ ИЗОБРАЖЕНИЙ ====================
print("\nВизуализация пар")
fig, axes = plt.subplots(5, 2, figsize=(10, 15))
for i in range(5):
    idx1, idx2 = random.sample(range(len(test_labels)), 2)

    # первое изображение
    img1 = Image.open(images[test_idx[idx1]]).resize((64, 64))
    axes[i, 0].imshow(img1)
    axes[i, 0].set_title(f"Класс: {classes[test_labels[idx1]]}")
    axes[i, 0].axis("off")

    # показываем второе и считаем расстояние
    img2 = Image.open(images[test_idx[idx2]]).resize((64, 64))
    axes[i, 1].imshow(img2)

    with torch.no_grad():
        e1 = model(transform(img1).unsqueeze(0).to(device)).cpu().numpy().flatten()
        e2 = model(transform(img2).unsqueeze(0).to(device)).cpu().numpy().flatten()
        e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
        dist = 1 - np.dot(e1, e2)

    axes[i, 1].set_title(f"Класс: {classes[test_labels[idx2]]}\nРасст: {dist:.3f}")
    axes[i, 1].axis("off")

plt.tight_layout()
plt.savefig("pairs.png")
plt.show()
print("\nSaved")

# s = √2 * log(C - 1), C = кол-во классов

# # ==================== ФИНАЛЬНАЯ ТОЧНОСТЬ ====================
# print("\n=== ОЦЕНКА ТОЧНОСТИ ===")
#
# model.eval()
# correct = 0
# total = 0

# with torch.no_grad():
#     for imgs, lbls in load_data(test_idx):
#         imgs, lbls = imgs.to(device), lbls.to(device)
#
#         # Получаем эмбеддинги
#         embeddings = model(imgs)
#
#         # Нормализуем эмбеддинги
#         embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
#
#         # Получаем веса классов из ArcFace (они уже нормализованы внутри loss_fn)
#         W = loss_fn.W  # [embed_size, num_classes]
#
#         # Вычисляем косинусное сходство (логиты)
#         logits = embeddings @ W  # [batch_size, num_classes]
#
#         # Умножаем на scale (как при обучении)
#         logits = logits * loss_fn.scale
#
#         # Предсказания
#         preds = logits.argmax(dim=1)
#
#         correct += (preds == lbls).sum().item()
#         total += lbls.size(0)
#
# accuracy = correct / total
# print(f"\nТочность: {accuracy:.2%}")
