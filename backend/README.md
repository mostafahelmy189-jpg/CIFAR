# CIFAR-10 FastAPI Backend

Endpoints:
- GET /health
- POST /predict (multipart form-data: file)

Run:
pip install -r requirements.txt
uvicorn main:app --reload
