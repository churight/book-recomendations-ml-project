FROM python:3.12-slim

WORKDIR /app

COPY frontend/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY frontend /app

CMD ["streamlit", "run". "app.py"]
