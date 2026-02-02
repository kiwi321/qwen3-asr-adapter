import os
import base64
import logging
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException, Body, Form
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Qwen3-ASR Adapter")

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALIYUN_API_KEY = os.getenv("ALIYUN_API_KEY")
ALIYUN_ENDPOINT = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
# Default model if not specified, though usually the caller might restrict it.
# The user requirement specified 'qwen3-asr-flash'.
DEFAULT_MODEL = "qwen3-asr-flash" 

@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str = Form(default=DEFAULT_MODEL),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    temperature: Optional[float] = Form(None),
):
    """
    Mimics OpenAI Whisper API but forwards to Aliyun Qwen3-ASR.
    """
    if not ALIYUN_API_KEY:
        logger.error("ALIYUN_API_KEY is not set.")
        raise HTTPException(status_code=500, detail="Server misconfiguration: ALIYUN_API_KEY missing.")

    try:
        # 1. Read file
        file_bytes = await file.read()
        
        # 2. Convert to Base64
        base64_audio = base64.b64encode(file_bytes).decode('utf-8')
        
        # Determine mime type (simple check)
        filename = file.filename.lower() if file.filename else "audio.mp3"
        mime_type = "audio/mpeg" # Default fallback
        if filename.endswith(".wav"):
            mime_type = "audio/wav"
        elif filename.endswith(".mp4") or filename.endswith(".m4a"):
            mime_type = "audio/mp4"
        elif filename.endswith(".ogg"):
            mime_type = "audio/ogg"
        elif filename.endswith(".mp3"):
            mime_type = "audio/mp3"
        elif filename.endswith(".webm"):
            mime_type = "audio/webm"
            
        data_uri = f"data:{mime_type};base64,{base64_audio}"

        # 3. Construct Aliyun Qwen Payload
        # Using OpenAI Compatible Chat Completion format for Multimodal
        payload = {
            "model": model, 
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url": data_uri
                            }
                        },
                        # Note: Qwen Audio often just needs the audio, but sometimes a text prompt helps.
                        # If the user provided a prompt param (from standard Whisper API), we can inject it.
                        {"type": "text", "text": prompt if prompt else "Please transcribe the audio content verbatim."}
                    ]
                }
            ]
        }
        
        logger.info(f"Sending request to Aliyun for model: {model}, file size: {len(file_bytes)} bytes")

        # 4. Send Request
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                ALIYUN_ENDPOINT,
                headers={
                    "Authorization": f"Bearer {ALIYUN_API_KEY}",
                    "Content-Type": "application/json"
                },
                json=payload
            )

            # Error Handling for Upstream
            if response.status_code != 200:
                error_detail = response.text
                logger.error(f"Aliyun API Error ({response.status_code}): {error_detail}")
                raise HTTPException(status_code=response.status_code, detail=f"Upstream provider error: {error_detail}")

            data = response.json()
            
            # 5. Extract Text
            # Expected format: choices[0].message.content
            try:
                transcription_text = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError) as e:
                logger.error(f"Unexpected response format: {data}")
                raise HTTPException(status_code=502, detail="Invalid response format from upstream provider.")

            # 6. Return standard OpenAI Whisper format
            # OpenAI `verbose_json` has more fields, but `json` is just {"text": "..."}
            return {"text": transcription_text}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Internal processing error")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok"}
