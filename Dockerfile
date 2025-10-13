# Use RunPod's PyTorch base image
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    runpod \
    transformers>=4.52.1 \
    torch \
    torchaudio \
    soundfile \
    librosa \
    accelerate \
    datasets

# Copy handler script
COPY handler.py /app/handler.py

# Pre-download the model to reduce cold start time (optional but recommended)
RUN python -c "from transformers import CsmForConditionalGeneration, AutoProcessor; \
    model_id='sesame/csm-1b'; \
    AutoProcessor.from_pretrained(model_id); \
    CsmForConditionalGeneration.from_pretrained(model_id)"

# Set the handler as the entrypoint
CMD ["python", "-u", "handler.py"]
