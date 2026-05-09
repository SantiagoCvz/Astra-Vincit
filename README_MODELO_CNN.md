# 🍄 CNN Clasificador de Hongos Micorrízicos Arbusculares

## Descripción del Modelo

Modelo de Red Neuronal Convolucional (CNN) que clasifica imágenes de hongos en **3 categorías**:

| Categoría | Descripción | Acciones Requeridas |
|-----------|-------------|-------------------|
| **Healthy** 🟢 | Simbiosis perfecta. Hongo y planta en equilibrio óptimo. | Mantener condiciones actuales |
| **Stressed** 🟡 | Presencia de plomo o falta de nutrientes. El hongo necesita estimulación. | Activar hongo: aumentar humedad/nutrientes |
| **Infected** 🔴 | Fusarium se volvió patógeno. Requiere reducción de humedad/nutrientes. | Reducir humedad/nutrientes, aplicar tratamiento |

---

## Estructura del Modelo CNN

### Arquitectura de Capas

```
Entrada (224x224x3)
    ↓
[Bloque 1: Conv→BN→Conv→BN→MaxPool→Dropout]  (32 filtros)
    ↓
[Bloque 2: Conv→BN→Conv→BN→MaxPool→Dropout]  (64 filtros)
    ↓
[Bloque 3: Conv→BN→Conv→BN→MaxPool→Dropout]  (128 filtros)
    ↓
[Bloque 4: Conv→BN→Conv→BN→MaxPool→Dropout]  (256 filtros)
    ↓
Flatten
    ↓
Dense(512)→BN→Dropout
    ↓
Dense(256)→BN→Dropout
    ↓
Dense(3)→Softmax [Healthy | Stressed | Infected]
```

**Técnicas Utilizadas:**
- ✓ Batch Normalization (acelera convergencia)
- ✓ Dropout (previene overfitting)
- ✓ Data Augmentation (rotación, zoom, flip)
- ✓ Early Stopping (detiene entrenamiento cuando val_loss no mejora)
- ✓ Learning Rate Reduction (ajusta tasa de aprendizaje dinámicamente)

---

## 🚀 Cómo Ejecutar

### Prerequisitos

```bash
pip install tensorflow numpy scikit-learn matplotlib seaborn pillow
```

### Paso 1: Ejecutar Entrenamiento

```bash
python modelo_ML.py
```

El script automáticamente:
1. ✅ Genera **dataset sintético** (50 imágenes por clase)
2. ✅ Carga y preprocesa imágenes
3. ✅ Construye el modelo CNN
4. ✅ Entrena durante hasta 50 épocas (con early stopping)
5. ✅ Evalúa en datos de prueba
6. ✅ Genera gráficos de entrenamiento
7. ✅ Guarda el modelo como `modelo_hongos_cnn.h5`

### Paso 2: Archivos Generados

```
├── modelo_ML.py                    # Script principal
├── modelo_hongos_cnn.h5           # Modelo entrenado
├── training_history.png           # Gráficos de accuracy/loss
├── confusion_matrix.png           # Matriz de confusión
└── dataset/                       # Dataset sintético
    ├── Healthy/                   # Imágenes verdes
    ├── Stressed/                  # Imágenes amarillo/marrón
    └── Infected/                  # Imágenes rojo/negro
```

---

## 📊 Resultados Esperados

**Métricas Principales:**
- Train Accuracy: ~85-95%
- Validation Accuracy: ~80-90%
- Test Accuracy: ~75-85%

**Ejemplo de Salida:**

```
Classification Report:
              precision    recall  f1-score   support

      Healthy       0.85      0.88      0.86        14
     Stressed       0.82      0.79      0.80        14
     Infected       0.88      0.86      0.87        14

    accuracy                           0.84        42
   macro avg       0.85      0.84      0.84        42
weighted avg       0.85      0.84      0.84        42
```

---

## 🔧 Parámetros Configurables

En `modelo_ML.py`, editar la sección **CONFIGURACIÓN**:

```python
IMAGE_SIZE = (224, 224)      # Tamaño de entrada
BATCH_SIZE = 32              # Muestras por iteración
EPOCHS = 50                  # Máximo número de épocas
LEARNING_RATE = 0.001        # Tasa de aprendizaje inicial
VALIDATION_SPLIT = 0.2       # Porcentaje validación
TEST_SPLIT = 0.1             # Porcentaje prueba
```

---

## 🎯 Casos de Uso

### 1. Usar el Modelo Entrenado

```python
from tensorflow import keras
import numpy as np
from PIL import Image

# Cargar modelo
model = keras.models.load_model('modelo_hongos_cnn.h5')

# Predecir en imagen
img = Image.open('mi_imagen.jpg').resize((224, 224))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
class_names = ['Healthy', 'Stressed', 'Infected']
predicted_class = class_names[np.argmax(prediction[0])]
confidence = np.max(prediction[0]) * 100

print(f"Predicción: {predicted_class} ({confidence:.2f}%)")
```

### 2. Integrar con tu Sistema de Control

```python
def get_action_from_classification(prediction):
    """
    Traduce clasificación a acción de control
    """
    class_names = ['Healthy', 'Stressed', 'Infected']
    predicted_class = class_names[np.argmax(prediction)]
    
    actions = {
        'Healthy': {'action': 'MANTENER', 'humedad': 60, 'nutrientes': 'normal'},
        'Stressed': {'action': 'ESTIMULAR_HONGO', 'humedad': 75, 'nutrientes': 'alto'},
        'Infected': {'action': 'TRATAR', 'humedad': 40, 'nutrientes': 'bajo'}
    }
    
    return actions[predicted_class]
```

---

## 📈 Cómo Mejorar el Modelo

### 1. Usar Datos Reales
Reemplaza `dataset/` con imágenes reales de hongos:
```bash
dataset/
├── Healthy/
│   ├── leaf_001.jpg
│   ├── leaf_002.jpg
│   └── ...
├── Stressed/
└── Infected/
```

### 2. Aumentar Dataset
- Captura más imágenes por clase (200-500+)
- Varía condiciones: luz, ángulo, escala

### 3. Transfer Learning
```python
# Usar modelo preentrenado (MobileNetV2, ResNet50, etc.)
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
```

### 4. Fine-tuning
Ajustar hiperparámetros:
- Aumentar EPOCHS (60-100)
- Reducir LEARNING_RATE (0.0005)
- Aumentar BATCH_SIZE (64)

---

## 🔍 Validación de Salida

Después de ejecutar, verificar:

1. ✅ **Archivos generados:**
   ```bash
   ls -la modelo_hongos_cnn.h5
   ls -la training_history.png
   ls -la confusion_matrix.png
   ```

2. ✅ **Dataset creado:**
   ```bash
   ls -la dataset/Healthy/ | wc -l    # ~50 imágenes
   ls -la dataset/Stressed/ | wc -l   # ~50 imágenes
   ls -la dataset/Infected/ | wc -l   # ~50 imágenes
   ```

3. ✅ **Verificar gráficos:**
   - `training_history.png`: Accuracy y Loss deben mejorar
   - `confusion_matrix.png`: Diagonal debe ser dominante

---

## 📝 Notas Importantes

- **Dataset Sintético**: Las primeras ejecuciones usan datos generados. Reemplaza con datos reales para mejor precisión.
- **GPU Recomendada**: Entrenamiento es más rápido con GPU (NVIDIA CUDA).
- **Regularización**: El modelo incluye dropout y batch normalization para prevenir overfitting.
- **Early Stopping**: Detiene automáticamente si no hay mejora en 5 épocas consecutivas.

---

## 🐛 Troubleshooting

| Problema | Solución |
|----------|----------|
| Error: `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| Error: CUDA/GPU | Instalar CUDA 11.2+ o usar CPU |
| Bajo accuracy (~33%) | Aumentar epochs, mejorar datos, aumentar BATCH_SIZE |
| OOM (Out of Memory) | Reducir IMAGE_SIZE, BATCH_SIZE o usar GPU |
| Imágenes no cargan | Asegurar formato JPG/PNG en `dataset/` |

---

**Autor:** Astra Vincit - Sistema Inteligente de Clasificación  
**Fecha:** Mayo 2026  
**Versión:** 1.0
