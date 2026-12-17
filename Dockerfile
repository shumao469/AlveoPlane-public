FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-app.txt .
RUN python -m pip install torch --index-url https://download.pytorch.org/whl/cpu && python -m pip install -r requirements-app.txt
COPY model/ model/
COPY web/ web/
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "web/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
