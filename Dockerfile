# Use RunPod's PyTorch base image with torch>=2.5
FROM runpod/pytorch:2.5.1-py3.10-cuda11.8.0-devel-ubuntu22.04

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
    runpod==1.7.3 \
    torch==2.5.1 \
    torchaudio==2.5.1 \
    transformers==4.52.1 \
    accelerate==1.9.0 \
    datasets==3.0.1 \
    soundfile==0.12.1 \
    librosa==0.10.2.post1 \
    safetensors>=0.3.0 \
    huggingface_hub>=0.26.0

# Copy handler script
COPY handler.py /app/handler.py

# Pre-download the model to reduce cold start time
RUN python -c "from transformers import CsmForConditionalGeneration, AutoProcessor; \
    model_id='sesame/csm-1b'; \
    AutoProcessor.from_pretrained(model_id); \
    CsmForConditionalGeneration.from_pretrained(model_id)"

# Set the handler as the entrypoint
CMD ["python", "-u", "handler.py"]
