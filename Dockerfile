FROM python:3.11-slim

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install CPU-only PyTorch FIRST (separate command)
RUN pip install --no-cache-dir \
    torch==2.5.0 \
    torchvision==0.20.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install other packages from requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Clean up to reduce size
RUN rm -rf /root/.cache/pip

# Copy application code
COPY ./app /app/app
COPY ./models /app/models

# Create temp directory
RUN mkdir -p /tmp/road_safety

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
