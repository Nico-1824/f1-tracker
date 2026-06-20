FROM python:slim
WORKDIR /app

COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt
COPY . .

EXPOSE 8000

CMD ["python", "app.py"]