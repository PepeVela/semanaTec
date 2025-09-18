
# --- Imports ---
import cv2, numpy as np, easyocr
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# Inicializar OCR (una sola vez)
reader = easyocr.Reader(['en','es'], gpu=False)

# Lista manual de archivos .jpg
IMGS = [
    "/workspaces/semanaTec/placa_1.jpg",
    "/workspaces/semanaTec/placa_4.jpg"
]


n_rows = len(IMGS)
plt.figure(figsize=(20, 4*n_rows))



for idx, path in enumerate(IMGS):

    # Leer la imagen
    bgr = cv2.imread(path)

    # Invertir la imagen
    inv = cv2.bitwise_not(bgr)

    # Imagen a escala de grises
    gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)

    # Creacion rango de mascara
    lower = np.array([245], dtype=np.uint8)
    upper = np.array([255], dtype=np.uint8)

    # Creacion de mascara
    mask = cv2.inRange(gray, lower, upper)

    # Aplicacion de mascara, Mantener solo blancos
    kept = cv2.bitwise_and(gray, gray, mask=mask)
    
    # Dilatador para eliminar manchas blancas de las letras
    dilated = cv2.dilate(kept, np.ones((5,5), np.uint8), iterations=1)

    # Erosionar imagenes para quitar pequeñlos detalles
    eroded = cv2.erode(dilated, np.ones((2,2), np.uint8), iterations=10)

    # Dilatar para mejor vision de las letras
    dilated2 = cv2.dilate(eroded, np.ones((5,5), np.uint8), iterations=2)

    # OCR para detectar texto
    results = reader.readtext(dilated2)
    texto = " ".join([t[1] for t in results]) if results else ""
    print("Texto detectado:", texto)



    base = idx*7

    plt.subplot(n_rows, 7, base+1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+2)
    plt.title("Invertida")
    plt.imshow(cv2.cvtColor(inv, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+3)
    plt.title("Gris")
    plt.imshow(cv2.cvtColor(gray, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+4)
    plt.title("Solo blancos")
    plt.imshow(cv2.cvtColor(kept, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+5)
    plt.title("Dilatacion")
    plt.imshow(cv2.cvtColor(dilated, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+6)
    plt.title("Erosion")
    plt.imshow(cv2.cvtColor(eroded, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(n_rows, 7, base+7)
    plt.title("2da Dilatacion")
    plt.imshow(cv2.cvtColor(dilated2, cv2.COLOR_BGR2RGB))
    plt.axis("off")


# Guardar el grid a archivo (misma carpeta del script)
from pathlib import Path
Path("salidas").mkdir(exist_ok=True)
plt.savefig(Path("salidas") / "grid_pipeline.png", dpi=200)

plt.show()






