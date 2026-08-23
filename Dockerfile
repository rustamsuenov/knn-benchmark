FROM python:3.12.14-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY research/knn_breast_cancer.py ./research/knn_breast_cancer.py

ENV MPLBACKEND=Agg

CMD ["python", "research/knn_breast_cancer.py"]
