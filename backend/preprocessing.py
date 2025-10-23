# preprocessing.py
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

def preprocess_image(image, target_size=(32, 32)):
    """
    Resize image (PIL Image) to target_size and normalize to [0,1].
    Returns batch array shape (1, H, W, C).
    """
    image = image.resize(target_size)
    img_array = img_to_array(image)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array
