"""
Script de Instalación y Ejecución Rápida
Ejecutar: python setup_and_train.py
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(cmd, description):
    """Ejecuta un comando y reporta resultado."""
    print(f"\n🔧 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} - OK")
            return True
        else:
            print(f"❌ {description} - FALLÓ")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def check_python_version():
    """Verifica versión de Python."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ requerido (tienes {version.major}.{version.minor})")
        sys.exit(1)
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")

def main():
    print("=" * 80)
    print("🍄 CONFIGURACIÓN Y ENTRENAMIENTO - CNN HONGOS MICORRÍZICOS")
    print("=" * 80)
    
    # 1. Verificar Python
    print("\n📋 VERIFICACIÓN DE REQUISITOS")
    check_python_version()
    
    # 2. Instalar dependencias
    print("\n📦 INSTALANDO DEPENDENCIAS")
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", 
                       "Instalación de paquetes"):
        print("⚠️  Continuando con setup...")
    
    # 3. Crear carpetas
    print("\n📁 CREANDO ESTRUCTURA DE CARPETAS")
    for folder in ['dataset', 'dataset/Healthy', 'dataset/Stressed', 'dataset/Infected', 'logs']:
        Path(folder).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {folder}/")
    
    # 4. Entrenar modelo
    print("\n🚀 INICIANDO ENTRENAMIENTO")
    print("-" * 80)
    os.system(f"{sys.executable} modelo_ML.py")
    print("-" * 80)
    
    # 5. Verificar salida
    print("\n✅ VERIFICACIÓN DE RESULTADOS")
    files_to_check = [
        ('modelo_hongos_cnn.h5', 'Modelo entrenado'),
        ('training_history.png', 'Gráficos de entrenamiento'),
        ('confusion_matrix.png', 'Matriz de confusión'),
    ]
    
    for filename, description in files_to_check:
        if Path(filename).exists():
            size = Path(filename).stat().st_size / (1024 * 1024)  # Size in MB
            print(f"  ✅ {description}: {filename} ({size:.2f} MB)")
        else:
            print(f"  ⚠️  {description}: {filename} (no encontrado)")
    
    # 6. Instrucciones finales
    print("\n" + "=" * 80)
    print("🎉 CONFIGURACIÓN COMPLETADA")
    print("=" * 80)
    print("\n📚 Próximos pasos:")
    print("  1. Ver gráficos: training_history.png, confusion_matrix.png")
    print("  2. Hacer predicción: python predict.py <ruta_imagen>")
    print("     Ej: python predict.py dataset/Healthy/Healthy_001.jpg")
    print("  3. Usar modelo: from tensorflow import keras")
    print("     model = keras.models.load_model('modelo_hongos_cnn.h5')")
    print("\n📖 Documentación: Ver README_MODELO_CNN.md")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
