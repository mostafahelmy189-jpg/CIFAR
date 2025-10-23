# CIFAR-10 FastAPI Backend
# CIFAR-10 Image Classification Project

## 🧠 Overview
This project trains a Convolutional Neural Network (CNN) on the CIFAR-10 dataset to classify 10 image categories (airplane, car, bird, etc.).

---

## 📂 Dataset
- Source: CIFAR-10 (from Keras Datasets)
- 60,000 color images (32×32)
- 10 classes, each with 6,000 images
- Split:
  - 70% Training
  - 15% Validation
  - 15% Testing

---

## ⚙️ Model Architecture
- **Base:** CNN (Conv2D + MaxPooling)
- **Activation:** ReLU
- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Metrics:** Accuracy

---

## 🧩 Project Structure
project/
│
├── backend/ # FastAPI app
│ └── main.py
├── frontend/ # React app
├── docker-compose.yml
└── README.md

---

## 🚀 Run Locally with Docker
```bash
docker-compose build
docker-compose up
