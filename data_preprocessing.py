import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import cifar10
from sklearn.model_selection import train_test_split


def load_and_split():
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    X = np.concatenate([x_train, x_test], axis=0)
    Y = np.concatenate([y_train, y_test], axis=0)

    X = X.astype("float32") / 255.0

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, Y, test_size=0.3, random_state=42, stratify=Y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_generators(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=64):
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    test_val_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size)
    val_gen = test_val_datagen.flow(X_val, y_val, batch_size=batch_size)
    test_gen = test_val_datagen.flow(X_test, y_test, batch_size=batch_size, shuffle=False)

    return train_gen, val_gen, test_gen


def save_sample_images(X_train, y_train, train_gen, output_dir="samples"):
    os.makedirs(output_dir, exist_ok=True)

    for i in range(5):
        plt.imshow(X_train[i])
        plt.axis('off')
        plt.savefig(f"{output_dir}/original_{i}.png")
        plt.close()

    aug_iter = next(train_gen)[0]
    for i in range(5):
        plt.imshow(aug_iter[i])
        plt.axis('off')
        plt.savefig(f"{output_dir}/augmented_{i}.png")
        plt.close()

    plt.figure(figsize=(8,4))
    plt.hist(y_train, bins=10, rwidth=0.8)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.savefig(f"{output_dir}/class_distribution.png")
    plt.close()
