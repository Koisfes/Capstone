# Use Python 3.8 to match your current environment
FROM python:3.8-slim

ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (needed for OpenCV, etc.)
RUN apt-get update && apt-get install -y \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    wget \
    unzip \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first to leverage build caching
COPY requirements.txt .

# Install dependencies using pip (no cache for smaller image)
RUN pip install --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Default command: run your watcher service
CMD ["python", "watch_and_infer.py"]
