FROM python:3.11-slim

WORKDIR /app

# System deps for audio + faster install
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy agent code
COPY agent.py .

# Worker entrypoint
CMD ["python", "agent.py", "start"]