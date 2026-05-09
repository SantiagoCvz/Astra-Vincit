# 📚 ÍNDICE DE ARCHIVOS - SISTEMA CNN HONGOS MICORRÍZICOS

## 🎯 Archivos Principales (Listos para Entrenar)

### 1. **modelo_ML.py** ⭐ ARCHIVO PRINCIPAL
```
Descripción: Modelo CNN completo + generador de datos sintéticos + entrenamiento
Funciones principales:
  - build_cnn_model(): Construye arquitectura CNN de 4 bloques
  - generate_synthetic_dataset(): Crea 150 imágenes sintéticas (50 por clase)
  - load_and_prepare_data(): Carga y normaliza imágenes
  - train_model(): Entrena con data augmentation
  - evaluate_model(): Evalúa precisión y genera matriz de confusión
  - plot_training_history(): Visualiza gráficos
  - predict_image(): Predice clase de imagen individual

Uso:
  python modelo_ML.py

Salida:
  ✓ modelo_hongos_cnn.h5 (modelo entrenado)
  ✓ training_history.png (gráficos)
  ✓ confusion_matrix.png (matriz)
  ✓ dataset/ (150 imágenes sintéticas)
```

---

### 2. **predict.py** 🔮 PREDICCIONES
```
Descripción: Script para hacer predicciones en imágenes individuales
Incluye: Interfaz amigable, guía de acciones, confianza por clase

Uso:
  python predict.py dataset/Healthy/Healthy_001.jpg
  python predict.py mi_imagen.jpg

Salida:
  ✓ Estado de salud (Healthy/Stressed/Infected)
  ✓ Confianza de predicción (%)
  ✓ Acciones recomendadas
  ✓ Parámetros óptimos (humedad, nutrientes)
```

---

### 3. **setup_and_train.py** 🚀 AUTOMATIZADO
```
Descripción: Script todo-en-uno: instala dependencias → entrena → valida

Uso:
  python setup_and_train.py

Hace:
  1. Verifica Python 3.8+
  2. Instala requisitos (tensorflow, numpy, etc.)
  3. Crea carpetas necesarias
  4. Ejecuta modelo_ML.py
  5. Verifica resultados
```

---

## 📖 Documentación

### **README_MODELO_CNN.md**
```
Documentación completa:
  • Descripción de arquitectura CNN
  • Parámetros configurables
  • Cómo ejecutar paso a paso
  • Casos de uso y ejemplos de código
  • Troubleshooting
  • Cómo mejorar el modelo
```

---

## 📦 Dependencias

### **requirements.txt**
```
tensorflow>=2.12.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
Pillow>=9.5.0

Instalar:
  pip install -r requirements.txt
```

---

## 📂 Estructura de Directorios Generada

```
Astra Vincit/
├── modelo_ML.py                 ⭐ ARCHIVO PRINCIPAL
├── predict.py                   🔮 PREDICCIONES
├── setup_and_train.py           🚀 AUTOMATIZADO
├── requirements.txt             📦 DEPENDENCIAS
├── README_MODELO_CNN.md         📖 DOCUMENTACIÓN
├── INDICE_ARCHIVOS.md          (este archivo)
├── modelo_hongos_cnn.h5        [Generado] Modelo entrenado
├── training_history.png        [Generado] Gráficos de entrenamiento
├── confusion_matrix.png        [Generado] Matriz de confusión
│
└── dataset/                     [Generado] 150 imágenes sintéticas
    ├── Healthy/                 (50 imágenes verdes)
    ├── Stressed/                (50 imágenes amarillo/marrón)
    └── Infected/                (50 imágenes rojo/negro)
```

---

## 🚀 INICIO RÁPIDO (3 PASOS)

### Opción A: Automático (Recomendado)
```bash
# Un solo comando - instala todo y entrena
python setup_and_train.py
```

### Opción B: Manual
```bash
# Paso 1: Instalar dependencias
pip install -r requirements.txt

# Paso 2: Entrenar modelo
python modelo_ML.py

# Paso 3: Hacer predicción
python predict.py dataset/Healthy/Healthy_001.jpg
```

---

## 🎯 CARACTERÍSTICAS DEL MODELO

### Arquitectura
- ✅ 4 bloques convolucionales (32→64→128→256 filtros)
- ✅ Batch Normalization en cada bloque
- ✅ Dropout (0.25 en convolucionales, 0.5 en densas)
- ✅ MaxPooling para reducción de dimensionalidad
- ✅ Capas densas clasificadoras (512→256→3)

### Entrenamiento
- ✅ Data Augmentation (rotación, zoom, flip)
- ✅ Early Stopping (paciencia 5 épocas)
- ✅ Learning Rate Reduction (factor 0.5)
- ✅ Validación en tiempo real
- ✅ Optimizador Adam

### Evaluación
- ✅ Métricas: Accuracy, Precision, Recall, F1-Score
- ✅ Matriz de confusión
- ✅ Gráficos de accuracy/loss
- ✅ Reportes por clase

---

## 📊 DATOS DE SALIDA ESPERADOS

### Durante Entrenamiento
```
Epoch 1/50
12/12 [==============================] - 2s - loss: 1.0945 - accuracy: 0.5250 
                                              - val_loss: 1.0564 - val_accuracy: 0.6000
Epoch 2/50
12/12 [==============================] - 1s - loss: 0.8723 - accuracy: 0.6875 
                                              - val_loss: 0.7234 - val_accuracy: 0.7500
...
```

### Resultados Finales
```
Test Accuracy: 0.8429 (84.29%)

Classification Report:
              precision    recall  f1-score   support
      Healthy       0.86      0.86      0.86        14
     Stressed       0.86      0.79      0.82        14
     Infected       0.81      0.93      0.87        14
       accuracy                           0.84        42
```

---

## 🔧 PARÁMETROS PERSONALIZABLES

En `modelo_ML.py`, sección **CONFIGURACIÓN**:

```python
IMAGE_SIZE = (224, 224)      # Resolución entrada
BATCH_SIZE = 32              # Muestras/iteración
EPOCHS = 50                  # Máx épocas
LEARNING_RATE = 0.001        # Tasa aprendizaje
VALIDATION_SPLIT = 0.2       # % validación (20%)
TEST_SPLIT = 0.1             # % prueba (10%)
```

---

## ✅ CHECKLIST PREVIO AL ENTRENAMIENTO

- [ ] Python 3.8+ instalado
- [ ] TensorFlow 2.12+ disponible
- [ ] Archivo `modelo_ML.py` presente
- [ ] Archivo `requirements.txt` presente
- [ ] Suficiente espacio en disco (~500MB)
- [ ] GPU disponible (opcional, acelera 5-10x)

---

## 🎓 PRÓXIMOS PASOS

### Entrenamiento Básico
1. `python setup_and_train.py` → Ejecuta todo automáticamente

### Predicción
2. `python predict.py dataset/Healthy/Healthy_001.jpg` → Test el modelo

### Integración
3. Cargar modelo en tu código:
```python
from tensorflow import keras
model = keras.models.load_model('modelo_hongos_cnn.h5')
```

### Mejora Continua
4. Usar datos reales en lugar de sintéticos
5. Aumentar tamaño dataset (200-500 imágenes/clase)
6. Experimentar con Transfer Learning
7. Fine-tuning de hiperparámetros

---

## 📞 SOPORTE TÉCNICO

**Error: ModuleNotFoundError**
```bash
pip install tensorflow
```

**Error: CUDA/GPU**
```bash
# Forzar CPU
TF_CPP_MIN_LOG_LEVEL=2 python modelo_ML.py
```

**Error: Memoria insuficiente**
```python
# En modelo_ML.py, reducir:
IMAGE_SIZE = (160, 160)  # en lugar de (224, 224)
BATCH_SIZE = 16          # en lugar de 32
```

---

## 📝 VERSIÓN Y FECHA

- **Versión:** 1.0
- **Fecha:** Mayo 2026
- **Proyecto:** Astra Vincit - Sistema de Clasificación Inteligente
- **Categorías:** Healthy | Stressed | Infected

---

**¡Listo para entrenar tu modelo CNN!** 🚀🍄
