import os
import cv2
import numpy as np
import json

# Crear directorios
os.makedirs('data/01_raw', exist_ok=True)
os.makedirs('data/08_reporting', exist_ok=True)

# Crear imagen si no existe
if not os.path.exists('data/01_raw/imagen1.jpg'):
    img = np.random.randint(0, 255, (200, 200), dtype=np.uint8)
    cv2.imwrite('data/01_raw/imagen1.jpg', img)
    print('✅ Imagen creada')

# Leer y analizar
img = cv2.imread('data/01_raw/imagen1.jpg', 0)
hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
clasif = 'oscura' if hist[:128].sum() > hist[128:].sum() else 'clara'

# Guardar resultado
resultado = {
    'ruta_imagen': 'data/01_raw/imagen1.jpg',
    'clasificacion': clasif,
    'histograma': hist.tolist()
}

with open('data/08_reporting/resultado_analisis.json', 'w') as f:
    json.dump(resultado, f, indent=2)

print(f'✅ Clasificación: {clasif}')
print('✅ Resultado guardado en data/08_reporting/resultado_analisis.json')