import os
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load the trained model
BASE_DIR = os.getcwd()
MODEL_PATH = os.path.join(BASE_DIR, "crop_recommendation_model.h5")
model = load_model(MODEL_PATH)

# Define class names
class_names = ['Alluvial_Soil', 'Black_Soil', 'Clay_Soil', 'Red_Soil', 'Sandy_Soil', 'Laterite_Soil', 'Yellow_Soil']

# Ask user for image path
img_path = input("\nEnter full path of the image to predict: ").strip()

# Check if path exists
if not os.path.exists(img_path):
    print("❌ Image not found! Please enter a valid path.")
    exit()

# Load and preprocess image
img = Image.open(img_path).resize((128, 128))
img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

# Predict
pred = model.predict(img_array)
predicted_class = np.argmax(pred, axis=1)[0]

print(f"\n✅ Predicted Class: {class_names[predicted_class]}")
