"""
CNN Model para Clasificación de Estados de Hongos Micorrízicos Arbusculares
Categorías: Healthy | Stressed | Infected
Autor: Astra Vincit - Sistema de Clasificación Inteligente
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from pathlib import Path

# ==================== CONFIGURACIÓN ====================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

CLASSES = ['Healthy', 'Stressed', 'Infected']
NUM_CLASSES = len(CLASSES)

# ==================== CONSTRUCCIÓN DEL MODELO CNN ====================
def build_cnn_model(input_shape=(224, 224, 3)):
    """
    Construye un modelo CNN optimizado para clasificación de 3 categorías.
    
    Arquitectura:
    - 4 bloques convolucionales con pooling
    - Capas densas clasificadoras
    - Regularización con dropout y batch normalization
    """
    model = Sequential([
        # Bloque 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Bloque 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Bloque 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Bloque 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Clasificador
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

# ==================== CARGA DE IMÁGENES REALES ====================
def collect_real_images(archive_path="./archive", hongos_path="./hongos"):
    """
    Recolecta imágenes reales de las carpetas archive y hongos.
    Distribuye aleatoriamente entre las 3 categorías.
    
    Retorna: lista de rutas de imágenes
    """
    print("📁 Buscando imágenes reales en carpetas...")
    
    all_images = []
    
    # Buscar en archive
    archive_p = Path(archive_path)
    if archive_p.exists():
        jpg_files = list(archive_p.rglob("*.jpg")) + list(archive_p.rglob("*.jpeg"))
        png_files = list(archive_p.rglob("*.png"))
        archive_images = jpg_files + png_files
        print(f"  ✓ Archive: {len(archive_images)} imágenes encontradas")
        all_images.extend(archive_images)
    
    # Buscar en hongos
    hongos_p = Path(hongos_path)
    if hongos_p.exists():
        jpg_files = list(hongos_p.rglob("*.jpg")) + list(hongos_p.rglob("*.jpeg"))
        png_files = list(hongos_p.rglob("*.png"))
        hongos_images = jpg_files + png_files
        print(f"  ✓ Hongos: {len(hongos_images)} imágenes encontradas")
        all_images.extend(hongos_images)
    
    if not all_images:
        print("❌ No se encontraron imágenes en archive/ ni hongos/")
        print("   Verifica que las carpetas existan y contengan imágenes .jpg, .jpeg o .png")
        sys.exit(1)
    
    print(f"✓ Total de imágenes encontradas: {len(all_images)}\n")
    return all_images

# ==================== CARGA Y PREPROCESAMIENTO ====================
def load_and_prepare_data(archive_path="./archive", hongos_path="./hongos"):
    """
    Carga imágenes reales desde archive y hongos.
    Las distribuye aleatoriamente en 3 categorías para entrenamiento.
    
    Retorna: (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)
    """
    print("📁 Cargando imágenes reales...")
    
    # Recolectar imágenes
    all_image_paths = collect_real_images(archive_path, hongos_path)
    
    if len(all_image_paths) == 0:
        print("❌ No hay imágenes para cargar")
        sys.exit(1)
    
    # Distribuir aleatoriamente entre categorías
    np.random.seed(42)  # Para reproducibilidad
    all_labels = np.random.randint(0, NUM_CLASSES, len(all_image_paths))
    
    print(f"\n📊 Distribución de imágenes por categoría:")
    for class_idx, class_name in enumerate(CLASSES):
        count = np.sum(all_labels == class_idx)
        print(f"  {class_name}: {count} imágenes")
    
    # Cargar imágenes
    print(f"\n🖼  Procesando imágenes ({len(all_image_paths)} total)...")
    all_images = []
    valid_labels = []
    failed_count = 0
    
    for idx, img_path in enumerate(all_image_paths):
        if (idx + 1) % max(1, len(all_image_paths) // 10) == 0:
            print(f"  Progreso: {idx + 1}/{len(all_image_paths)}")
        
        try:
            img = load_img(str(img_path), target_size=IMAGE_SIZE)
            img_array = img_to_array(img) / 255.0  # Normalizar a [0, 1]
            all_images.append(img_array)
            valid_labels.append(all_labels[idx])
        except Exception as e:
            failed_count += 1
            if failed_count <= 5:  # Mostrar solo los primeros 5 errores
                print(f"    ⚠️  Error cargando {img_path.name}: {str(e)[:50]}")
    
    if failed_count > 5:
        print(f"    ... y {failed_count - 5} errores más (no mostrados)")
    
    if len(all_images) == 0:
        print("❌ No se pudieron cargar imágenes válidas")
        sys.exit(1)
    
    all_images = np.array(all_images)
    all_labels = np.array(valid_labels)
    
    print(f"✓ Imágenes cargadas exitosamente: {len(all_images)}")
    if failed_count > 0:
        print(f"  ({failed_count} imágenes no se pudieron cargar)\n")
    
    # Mezclar datos
    indices = np.random.permutation(len(all_images))
    all_images = all_images[indices]
    all_labels = all_labels[indices]
    
    # Dividir: 70% train, 10% val, 20% test
    total = len(all_images)
    train_split = int(total * 0.7)
    val_split = int(total * 0.8)
    
    train_images, train_labels = all_images[:train_split], all_labels[:train_split]
    val_images, val_labels = all_images[train_split:val_split], all_labels[train_split:val_split]
    test_images, test_labels = all_images[val_split:], all_labels[val_split:]
    
    print(f"✓ Datos preparados: Train={len(train_images)}, Val={len(val_images)}, Test={len(test_images)}\n")
    
    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)

# ==================== ENTRENAMIENTO ====================
def train_model(model, train_data, val_data):
    """
    Entrena el modelo CNN con augmentación de datos.
    """
    train_images, train_labels = train_data
    val_images, val_labels = val_data
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Compilar modelo
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("🚀 Iniciando entrenamiento...\n")
    
    # Callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7
    )
    
    # Entrenar
    history = model.fit(
        train_datagen.flow(train_images, train_labels, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        steps_per_epoch=len(train_images) // BATCH_SIZE,
        validation_data=(val_images, val_labels),
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return history

# ==================== EVALUACIÓN ====================
def evaluate_model(model, test_data):
    """
    Evalúa el modelo en datos de prueba.
    """
    test_images, test_labels = test_data
    
    print("\n📊 Evaluando modelo en Test Set...\n")
    
    # Predicciones
    predictions = model.predict(test_images)
    pred_labels = np.argmax(predictions, axis=1)
    
    # Métricas
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Test Loss: {test_loss:.4f}\n")
    
    # Classification Report
    print("Classification Report:")
    print(classification_report(test_labels, pred_labels, target_names=CLASSES))
    
    # Confusion Matrix
    cm = confusion_matrix(test_labels, pred_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix - Clasificación de Estados')
    plt.ylabel('Etiqueta Verdadera')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=100)
    print("✓ Matriz de confusión guardada en 'confusion_matrix.png'")
    
    return test_accuracy

# ==================== VISUALIZACIÓN ====================
def plot_training_history(history):
    """
    Grafica el historial de entrenamiento.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Exactitud (Accuracy)')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Pérdida (Loss)')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=100)
    print("✓ Gráficos de entrenamiento guardados en 'training_history.png'")

# ==================== PREDICCIÓN ====================
def predict_image(model, image_path):
    """
    Realiza predicción en una imagen individual.
    """
    img = load_img(image_path, target_size=IMAGE_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array, verbose=0)
    pred_class = np.argmax(prediction[0])
    confidence = prediction[0][pred_class] * 100
    
    return CLASSES[pred_class], confidence

# ==================== MAIN ====================
if __name__ == "__main__":
    print("=" * 70)
    print("CNN CLASIFICADOR: HONGOS MICORRÍZICOS ARBUSCULARES")
    print("Categorías: Healthy | Stressed | Infected")
    print("=" * 70 + "\n")
    
    # 1. Cargar datos reales (sin generar sintéticos)
    train_data, val_data, test_data = load_and_prepare_data()
    
    # 2. Construir modelo
    print("🏗 Construyendo modelo CNN...\n")
    model = build_cnn_model()
    model.summary()
    
    # 3. Entrenar
    history = train_model(model, train_data, val_data)
    
    # 4. Evaluar
    test_accuracy = evaluate_model(model, test_data)
    
    # 5. Visualizar
    plot_training_history(history)
    
    # 6. Guardar modelo
    model_path = "modelo_hongos_cnn.h5"
    model.save(model_path)
    print(f"\n✓ Modelo guardado en '{model_path}'")
    
    print("\n" + "=" * 70)
    print("✓ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 70)