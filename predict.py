"""
Script de Predicción Rápida - Clasificador CNN de Hongos
Uso: python predict.py <ruta_imagen>
"""

import sys
import numpy as np
from pathlib import Path
from tensorflow import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Configuración
IMAGE_SIZE = (224, 224)
CLASSES = ['Healthy', 'Stressed', 'Infected']
MODEL_PATH = 'modelo_hongos_cnn.h5'

# Mapeo de acciones
ACTION_GUIDE = {
    'Healthy': {
        'estado': '✅ SIMBIOSIS PERFECTA',
        'descripcion': 'Hongo y planta en equilibrio óptimo',
        'acciones': ['Mantener condiciones actuales', 'Monitoreo regular'],
        'humedad_recomendada': '60-70%',
        'nutrientes': 'Normal'
    },
    'Stressed': {
        'estado': '⚠️  BAJO ESTRÉS',
        'descripcion': 'Presencia de plomo o falta de nutrientes',
        'acciones': ['Activar hongo', 'Aumentar humedad', 'Aumentar nutrientes'],
        'humedad_recomendada': '70-80%',
        'nutrientes': 'Alto'
    },
    'Infected': {
        'estado': '🔴 PATÓGENO ACTIVO',
        'descripcion': 'Fusarium se volvió patógeno',
        'acciones': ['Reducir humedad', 'Reducir nutrientes', 'Aplicar tratamiento antifúngico'],
        'humedad_recomendada': '30-40%',
        'nutrientes': 'Bajo'
    }
}

def load_and_preprocess_image(image_path):
    """Carga y preprocesa una imagen."""
    try:
        img = load_img(image_path, target_size=IMAGE_SIZE)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except FileNotFoundError:
        print(f"❌ Error: Archivo no encontrado: {image_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error al procesar imagen: {e}")
        sys.exit(1)

def load_model():
    """Carga el modelo entrenado."""
    if not Path(MODEL_PATH).exists():
        print(f"❌ Error: Modelo no encontrado en '{MODEL_PATH}'")
        print(f"Primero ejecuta: python modelo_ML.py")
        sys.exit(1)
    
    try:
        model = keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        print(f"❌ Error al cargar modelo: {e}")
        sys.exit(1)

def predict(model, image_array):
    """Realiza predicción."""
    predictions = model.predict(image_array, verbose=0)
    pred_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][pred_class_idx] * 100
    
    # Confianza por cada clase
    class_confidences = {
        CLASSES[i]: predictions[0][i] * 100 
        for i in range(len(CLASSES))
    }
    
    return CLASSES[pred_class_idx], confidence, class_confidences

def print_results(predicted_class, confidence, class_confidences, image_path):
    """Imprime resultados de forma legible."""
    guide = ACTION_GUIDE[predicted_class]
    
    print("\n" + "=" * 80)
    print(f"🖼 ANÁLISIS: {Path(image_path).name}")
    print("=" * 80)
    
    # Predicción principal
    print(f"\n{guide['estado']}")
    print(f"Descripción: {guide['descripcion']}")
    print(f"Confianza: {confidence:.2f}%")
    
    # Confianza por clase
    print("\n📊 Confianza por Categoría:")
    for cls in CLASSES:
        bar_length = int(class_confidences[cls] / 5)
        bar = "█" * bar_length + "░" * (20 - bar_length)
        print(f"  {cls:12} │ {bar} │ {class_confidences[cls]:6.2f}%")
    
    # Parámetros recomendados
    print(f"\n⚙️  PARÁMETROS RECOMENDADOS:")
    print(f"  Humedad: {guide['humedad_recomendada']}")
    print(f"  Nutrientes: {guide['nutrientes']}")
    
    # Acciones requeridas
    print(f"\n✓ ACCIONES REQUERIDAS:")
    for i, action in enumerate(guide['acciones'], 1):
        print(f"  {i}. {action}")
    
    print("\n" + "=" * 80 + "\n")

def main():
    if len(sys.argv) < 2:
        print("Uso: python predict.py <ruta_imagen>")
        print("Ejemplo: python predict.py dataset/Healthy/Healthy_001.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print("🤖 Cargando modelo...")
    model = load_model()
    
    print(f"🖼  Procesando imagen: {image_path}")
    img_array = load_and_preprocess_image(image_path)
    
    print("🧠 Realizando predicción...")
    predicted_class, confidence, class_confidences = predict(model, img_array)
    
    print_results(predicted_class, confidence, class_confidences, image_path)

if __name__ == "__main__":
    main()
