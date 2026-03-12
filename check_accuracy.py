import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# LOAD MODEL
model = tf.keras.models.load_model("crop_recommendation_model.h5")

# TEST DATA
test_data = ImageDataGenerator(rescale=1./255).flow_from_directory(
    "Orignal-Dataset",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',   # ✅ IMPORTANT FIX
    shuffle=False
)

# EVALUATE MODEL
loss, accuracy = model.evaluate(test_data)

print("\n✅ Test Accuracy:", accuracy*100,"%")
print("📉 Test Loss:", loss)
