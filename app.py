from fastapi import FastAPI, File, UploadFile # type: ignore
from fastapi.middleware.cors import CORSMiddleware # type: ignore
import tensorflow as tf # type: ignore
import numpy as np
from PIL import Image, ImageOps
import io

app = FastAPI()

# Permite peticiones desde React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carga el modelo
model = tf.keras.models.load_model('modelo_mnist.h5')

@app.post("/predecir")
async def predecir(imagen: UploadFile = File(...)):
    # Leer y preprocesar la imagen
    contenido = await imagen.read()
    img = Image.open(io.BytesIO(contenido)).convert('L').resize((28, 28))
    img_array = np.array(img) / 255.0
    img = ImageOps.invert(img)
    img_array = img_array.reshape(1, 28, 28, 1)

    # Predecir
    prediccion = model.predict(img_array)
    numero = int(np.argmax(prediccion))

    return {"numero": numero}