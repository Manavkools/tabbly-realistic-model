import base64
import io
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Union

import numpy as np
import runpod
import torch

from transformers import AutoProcessor, CsmForConditionalGeneration

from utils.audio import (
    ensure_24khz_mono_float32,
    load_audio_from_base64,
    load_audio_from_url,
)


MODEL_ID = os.environ.get("MODEL_ID", "sesame/csm-1b")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CsmWorker:
    def __init__(self) -> None:
        hf_token = os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, use_auth_token=hf_token)
        # device_map can be a string ("cuda"/"cpu") in recent Transformers
        self.model = CsmForConditionalGeneration.from_pretrained(
            MODEL_ID, device_map=DEVICE, use_auth_token=hf_token
        )

        # Reasonable defaults; can be overridden per request
        self.model.generation_config.max_length = 250
        self.model.generation_config.max_new_tokens = None

    @torch.inference_mode()
    def infer(
        self,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Expected payload schema:
        {
          "text": "Hello world",                      # simple single-utterance case
          "speaker_id": 0,                              # optional, defaults to 0

          # OR provide full conversation in CSM chat template structure:
          # "conversation": [
          #   {"role": "0", "content": [{"type": "text", "text": "..."}, {"type": "audio", "path": <see below>}]},
          #   {"role": "1", "content": [{"type": "text", "text": "..."}]}
          # ]

          # Reference audio inputs (optional):
          # Provide either URLs or base64 strings; we'll load and embed into conversation
          "reference_audios": [
            {"speaker_id": 0, "url": "https://...wav"},
            {"speaker_id": 1, "base64": "..."}
          ],

          # Generation options (all optional):
          "do_sample": false,
          "temperature": 1.0,
          "depth_decoder_do_sample": false,
          "depth_decoder_temperature": 1.0,
          "max_length": 250,
          "max_new_tokens": null
        }
        """

        # Build conversation if only simple text was given
        conversation = payload.get("conversation")
        text = payload.get("text")
        speaker_id = str(payload.get("speaker_id", 0))

        if conversation is None:
            if not isinstance(text, str) or len(text.strip()) == 0:
                return {"error": "Either 'conversation' or non-empty 'text' must be provided."}
            conversation = [
                {"role": speaker_id, "content": [{"type": "text", "text": text}]}
            ]

        # Inject reference audios into conversation if provided
        reference_audios = payload.get("reference_audios") or []
        for ref in reference_audios:
            ref_speaker = str(ref.get("speaker_id", 0))
            audio_array: Optional[np.ndarray] = None
            if "url" in ref and ref["url"]:
                audio_array = load_audio_from_url(ref["url"])  # float32 mono 24k
            elif "base64" in ref and ref["base64"]:
                audio_array = load_audio_from_base64(ref["base64"])  # float32 mono 24k
            if audio_array is None:
                continue

            conversation.append(
                {
                    "role": ref_speaker,
                    "content": [
                        {"type": "audio", "path": audio_array},
                    ],
                }
            )

        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
        ).to(DEVICE)

        # Per-request generation kwargs
        gen_kwargs: Dict[str, Any] = {}
        if "do_sample" in payload:
            gen_kwargs["do_sample"] = bool(payload["do_sample"])  # type: ignore[arg-type]
        if "depth_decoder_do_sample" in payload:
            gen_kwargs["depth_decoder_do_sample"] = bool(payload["depth_decoder_do_sample"])  # type: ignore[arg-type]
        if "temperature" in payload:
            gen_kwargs["temperature"] = float(payload["temperature"])  # type: ignore[arg-type]
        if "depth_decoder_temperature" in payload:
            gen_kwargs["depth_decoder_temperature"] = float(payload["depth_decoder_temperature"])  # type: ignore[arg-type]
        if "max_length" in payload and payload["max_length"] is not None:
            self.model.generation_config.max_length = int(payload["max_length"])  # type: ignore[arg-type]
        if "max_new_tokens" in payload:
            self.model.generation_config.max_new_tokens = (
                None if payload["max_new_tokens"] is None else int(payload["max_new_tokens"])  # type: ignore[arg-type]
            )

        # Generate audio codes and decode to wav via processor.save_audio
        audio_outputs = self.model.generate(**inputs, output_audio=True, **gen_kwargs)

        # model.generate can return a list for batch, or a tensor-like; normalize to list
        audio_list: List[Any]
        if isinstance(audio_outputs, (list, tuple)):
            audio_list = list(audio_outputs)
        else:
            audio_list = [audio_outputs]

        b64_list: List[str] = []
        for idx, audio_item in enumerate(audio_list):
            with tempfile.NamedTemporaryFile(suffix=f"_csm_{idx}.wav", delete=True) as tmpf:
                self.processor.save_audio(audio_item, tmpf.name)
                tmpf.flush()
                tmpf.seek(0)
                wav_bytes = tmpf.read()
            b64_list.append(base64.b64encode(wav_bytes).decode("utf-8"))

        if len(b64_list) == 1:
            return {"audio_base64": b64_list[0]}
        return {"audio_base64_list": b64_list}


_WORKER: Optional[CsmWorker] = None


def init_worker() -> CsmWorker:
    global _WORKER
    if _WORKER is None:
        _WORKER = CsmWorker()
    return _WORKER


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    worker = init_worker()
    input_obj: Dict[str, Any] = event.get("input", {}) if isinstance(event, dict) else {}
    try:
        result = worker.infer(input_obj)
        return {"status": "success", "output": result}
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "message": str(e)}


runpod.serverless.start({"handler": handler})


