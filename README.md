
## 🏗 Архитектура модели

### Сравниваемые архитектуры:

| Модель | Параметры | Преимущества | Недостатки |
|--------|-----------|--------------|------------|
| **ResNet50** | 25.6M | Хороший баланс скорости/точности, residual connections | Тяжеловат для мобильных устройств |
| **EfficientNet-B0** | 5.3M | Оптимальное соотношение параметров/точности | Требует точной настройки |
| **Vision Transformer (ViT)** | 86M | Лучшая точность на больших данных | Медленное обучение, много данных |

### Выбранная архитектура: **ResNet50 с Transfer Learning**

```python
model = models.resnet50(pretrained=True)
# Заморозка базовых слоев
for param in model.parameters():
    param.requires_grad = False
# Замена классификатора
model.fc = nn.Sequential(
    nn.Linear(2048, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)