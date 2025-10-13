import runpod
import torch
import base64
import io
import numpy as np
from transformers import CsmForConditionalGeneration, AutoProcessor
import soundfile as sf

# Global variables for model and processor
model = None
processor = None
device = None

def load_model():
    """Load the model and processor once during cold start"""
    global model, processor, device
    
    model_id = "sesame/csm-1b"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model on {device}...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = CsmForConditionalGeneration.from_pretrained(
        model_id, 
        device_map=device,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    print("Model loaded successfully!")

def decode_audio(audio_base64):
    """Decode base64 audio to numpy array"""
    audio_bytes = base64.b64decode(audio_base64)
    audio_buffer = io.BytesIO(audio_bytes)
    audio_array, sample_rate = sf.read(audio_buffer)
    
    # Resample to 24kHz if needed
    if sample_rate != 24000:
        import librosa
        audio_array = librosa.resample(audio_array, orig_sr=sample_rate, target_sr=24000)
    
    return audio_array

def encode_audio(audio_array, sample_rate=24000):
    """Encode numpy audio array to base64"""
    buffer = io.BytesIO()
    sf.write(buffer, audio_array, sample_rate, format='WAV')
    buffer.seek(0)
    audio_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    return audio_base64

def handler(job):
    """
    RunPod handler function
    
    Expected input format:
    {
        "text": "Hello from Sesame.",
        "speaker_id": 0,
        "context": [  # Optional
            {
                "text": "Previous utterance",
                "audio": "base64_encoded_audio",
                "speaker_id": 0
            }
        ],
        "max_new_tokens": 2048,  # Optional
        "temperature": 1.0,  # Optional
        "top_p": 0.95  # Optional
    }
    """
    try:
        job_input = job['input']
        
        # Extract parameters
        text = job_input.get('text')
        speaker_id = job_input.get('speaker_id', 0)
        context = job_input.get('context', [])
        max_new_tokens = job_input.get('max_new_tokens', 2048)
        temperature = job_input.get('temperature', 1.0)
        top_p = job_input.get('top_p', 0.95)
        
        if not text:
            return {"error": "Text parameter is required"}
        
        # Build conversation
        conversation = []
        
        # Add context if provided
        for ctx in context:
            content = [{"type": "text", "text": ctx['text']}]
            
            # Add audio if provided
            if 'audio' in ctx:
                audio_array = decode_audio(ctx['audio'])
                content.append({"type": "audio", "path": audio_array})
            
            conversation.append({
                "role": str(ctx.get('speaker_id', 0)),
                "content": content
            })
        
        # Add the target text to generate
        conversation.append({
            "role": str(speaker_id),
            "content": [{"type": "text", "text": text}]
        })
        
        # Prepare inputs
        inputs = processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
        ).to(device)
        
        # Generate audio
        with torch.no_grad():
            audio_output = model.generate(
                **inputs,
                output_audio=True,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True
            )
        
        # Convert to numpy and encode
        audio_array = audio_output.cpu().numpy().squeeze()
        audio_base64 = encode_audio(audio_array, sample_rate=24000)
        
        return {
            "audio": audio_base64,
            "sample_rate": 24000,
            "format": "wav"
        }
        
    except Exception as e:
        return {"error": str(e)}

# Load model on startup
load_model()

# Start the RunPod serverless worker
runpod.serverless.start({"handler": handler})
