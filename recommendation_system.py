# recommendation_system.py
# Sistema de recomendación de productos tecnológicos - Pía Zamorano

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# 1. Crear dataset de ejemplo (precio_usd, calificacion_usuarios, popularidad)
datos_productos = {
    'precio': [150, 800, 45, 1200, 60, 300, 950, 35, 500, 1100],
    'calificacion': [4.2, 4.8, 3.9, 4.9, 4.0, 4.5, 4.7, 3.5, 4.6, 4.8],
    'popularidad': [70, 95, 60, 98, 65, 80, 90, 50, 85, 92],
    'categoria_recomendada': [
        'Accesorios', 'Laptops', 'Periféricos', 'Laptops', 'Periféricos',
        'Monitores', 'Laptops', 'Accesorios', 'Monitores', 'Laptops'
    ]
}

data = pd.DataFrame(datos_productos)

# 2. Preprocesamiento: separar características (X) y etiqueta objetivo (y)
features = data[['precio', 'calificacion', 'popularidad']]
labels = data['categoria_recomendada']

# 3. Dividir en datos de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

# 4. Crear y entrenar el modelo de clasificación
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluar precisión del modelo
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo: {accuracy * 100:.2f}%")

# 6. Función de recomendación para nuevos productos
def recomendar_categoria(precio, calificacion, popularidad):
    nuevo_producto = pd.DataFrame(
        [[precio, calificacion, popularidad]],
        columns=['precio', 'calificacion', 'popularidad']
    )
    prediccion = model.predict(nuevo_producto)
    return prediccion[0]

# Ejemplo de ejecución
resultado = recomendar_categoria(850, 4.8, 91)
print(f"Categoría recomendada para el perfil ingresado: {resultado}")