# model_loader.py
import tensorflow as tf
import numpy as np
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_model(model_path: str = "best_model.h5"):
    """Load trained Keras model"""
    logger.info(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    logger.info("Model loaded.")
    return model, CLASS_NAMES

def predict_image(model, img_array, class_names):
    """Run prediction and return result"""
    preds = model.predict(img_array)  # shape (1, num_classes) or (1, num_logits)
    # if model outputs logits, use softmax; if already probabilities, skip softmax.
    try:
        import tensorflow as tf
        probs = tf.nn.softmax(preds[0]).numpy()
    except Exception:
        probs = preds[0]
        probs = np.array(probs) / np.sum(probs)

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    predictions_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    return pred_class, confidence, predictions_dict
