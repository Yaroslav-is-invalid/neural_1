import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Проверка доступности GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")

# Параметры
BATCH_SIZE = 32
IMG_SIZE = 224  # Стандартный размер для ResNet/EfficientNet
NUM_EPOCHS = 25
NUM_CLASSES = 2  # Бинарная классификация (здоров/болен)

# Трансформации для обучения (с аугментацией)
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Стандартные параметры ImageNet
])

# Трансформации для валидации (без аугментации)
val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Загрузка данных (предполагаем, что данные в формате ImageFolder)
try:
    # Путь к данным (замените на ваш)
    train_dataset = ImageFolder(root='./data/train', transform=train_transforms)
    val_dataset = ImageFolder(root='./data/val', transform=val_transforms)
    
    # Если нет отдельной папки val, можно разделить train
    # train_size = int(0.8 * len(full_dataset))
    # val_size = len(full_dataset) - train_size
    # train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    print(f"Классы: {train_dataset.classes}")
    print(f"Размер обучающей выборки: {len(train_dataset)}")
    print(f"Размер валидационной выборки: {len(val_dataset)}")
    
except FileNotFoundError:
    print("Папка с данными не найдена. Убедитесь, что данные загружены в папку './data'")
    # В случае отсутствия данных создадим синтетические для демонстрации кода
    # (в реальной задаче нужно загрузить PlantVillage или другие данные)
    print("Создание синтетических данных для демонстрации...")
    # Здесь можно добавить код загрузки PlantVillage через torchvision.datasets
    # или другого открытого датасета


def create_model(model_name='resnet50', num_classes=2):
    if model_name == 'resnet50':
        # Загружаем предобученную модель
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Замораживаем все слои (опционально)
        for param in model.parameters():
            param.requires_grad = False
        
        # Заменяем последний полносвязный слой под нашу задачу
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    elif model_name == 'efficientnet':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    else:  # Vision Transformer
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        
        num_features = model.heads.head.in_features
        model.heads.head = nn.Linear(num_features, num_classes)
    
    return model

# Инициализация модели
model = create_model(model_name='resnet50', num_classes=NUM_CLASSES)
model = model.to(device)

# Определение функции потерь и оптимизатора
criterion = nn.CrossEntropyLoss()
# Обучаем только классификатор (последние слои)
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# Планировщик скорости обучения
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels	

# Списки для сохранения метрик
train_losses, val_losses = [], []
train_accs, val_accs = [], []
train_f1s, val_f1s = [], []

best_val_f1 = 0.0
best_model_path = 'best_model.pth'

for epoch in range(NUM_EPOCHS):
    # Обучение
    train_loss, train_acc, train_f1 = train_epoch(model, train_loader, criterion, optimizer, device)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    train_f1s.append(train_f1)
    
    # Валидация
    val_loss, val_acc, val_f1, val_preds, val_labels = validate_epoch(model, val_loader, criterion, device)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    val_f1s.append(val_f1)
    
    # Обновление learning rate
    scheduler.step()
    
    # Сохранение лучшей модели по F1-score
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), best_model_path)
        print(f'Сохранена лучшая модель с F1: {val_f1:.4f}')
    
    print(f'Эпоха {epoch+1}/{NUM_EPOCHS}')
    print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}')
    print(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}')
    print('-' * 60)

print(f'Обучение завершено. Лучший F1 на валидации: {best_val_f1:.4f}')

# Загрузка лучшей модели
model.load_state_dict(torch.load(best_model_path))

# Получение финальных предсказаний на валидационной выборке
_, _, _, final_preds, final_labels = validate_epoch(model, val_loader, criterion, device)

# Confusion Matrix
cm = confusion_matrix(final_labels, final_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=train_dataset.classes, 
            yticklabels=train_dataset.classes)
plt.title('Confusion Matrix')
plt.ylabel('Истинный класс')
plt.xlabel('Предсказанный класс')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# Classification Report
print("\n" + "="*50)
print("ОТЧЕТ ПО КЛАССИФИКАЦИИ")
print("="*50)
print(classification_report(final_labels, final_preds, target_names=train_dataset.classes))

# Графики обучения
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# График потерь
axes[0].plot(train_losses, label='Train Loss')
axes[0].plot(val_losses, label='Val Loss')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Loss')
axes[0].set_title('Динамика потерь')
axes[0].legend()

# График точности
axes[1].plot(train_accs, label='Train Acc')
axes[1].plot(val_accs, label='Val Acc')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Динамика точности')
axes[1].legend()

# График F1
axes[2].plot(train_f1s, label='Train F1')
axes[2].plot(val_f1s, label='Val F1')
axes[2].set_xlabel('Эпоха')
axes[2].set_ylabel('F1 Score')
axes[2].set_title('Динамика F1')
axes[2].legend()

plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()

def predict_image(model, image_path, class_names, device):
    """
    Функция для предсказания класса одного изображения
    """
    # Загрузка и предобработка изображения
    image = Image.open(image_path).convert('RGB')
    
    # Применяем те же трансформации, что и для валидации
    image_tensor = val_transforms(image).unsqueeze(0).to(device)
    
    # Предсказание
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Исходное изображение
    axes[0].imshow(image)
    axes[0].set_title(f'Предсказание: {predicted_class}\nУверенность: {confidence_score:.3f}')
    axes[0].axis('off')
    
    # Диаграмма вероятностей
    probs = probabilities.cpu().numpy().flatten()
    axes[1].bar(class_names, probs)
    axes[1].set_ylabel('Вероятность')
    axes[1].set_title('Распределение вероятностей по классам')
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.show()
    
    return predicted_class, confidence_score

# Пример использования
# class_names = train_dataset.classes
# pred_class, confidence = predict_image(model, 'path_to_image.jpg', class_names, device)
# print(f'Класс: {pred_class}, Уверенность: {confidence:.3f}')