FROM python:3.13-slim

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
# COPY app/ ./app/
# COPY data/ ./data/
# COPY .env .

# Copy your working local app for local testing (uncomment if needed)
# Copy your working local app

# COPY app/ ./app/
# Copy your working local app
COPY app/main_local.py ./app/main.py
COPY app/__init__.py ./app/

# Copy data and models
COPY app/data/ESG_Data.csv ./app/data/
COPY app/models/ ./app/models/

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]