import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import uuid

from transcriber import AudioTranscriber  # your class

app = FastAPI(title="Audio Transcription API")

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
RESULT_DIR = "results"
FRONTEND_DIR = "frontend"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIR, exist_ok=True)

# Serve frontend folder
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Root → Serve index.html
@app.get("/")
async def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    return FileResponse(index_path)


# -------------------------------------------------
#  🟦 TRANSCRIBE API (Full Audio)
# -------------------------------------------------
@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("en-US"),
    model_type: str = Form("google"),
    whisper_model: str = Form("base"),
    full_audio: bool = Form(False)
):
    file_id = str(uuid.uuid4())
    audio_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")

    # Save uploaded file
    with open(audio_path, "wb") as f:
        f.write(await file.read())

    # Init transcriber
    transcriber = AudioTranscriber(
        language=language,
        model_type=model_type,
        whisper_model=whisper_model
    )

    # Output files
    json_output = os.path.join(RESULT_DIR, f"{file_id}.json")

    # Full audio transcription
    results = transcriber.process_audio(
        audio_path,
        json_output,
        use_full_audio=full_audio
    )

    if not results:
        return JSONResponse({"error": "Transcription failed"}, status_code=500)

    return {
        "status": "success",
        "mode": "transcribe",
        "json_file": f"/download/{file_id}.json",
        "text_file": f"/download/{file_id}.txt",
        "segments": results
    }


# -------------------------------------------------
#  🟩 DIARIZATION API (Chunk-Based)
# -------------------------------------------------
@app.post("/diarize")
async def diarize_audio(
    file: UploadFile = File(...),
    language: str = Form("en-US"),
    model_type: str = Form("whisper"),
    whisper_model: str = Form("base")
):
    file_id = str(uuid.uuid4())
    audio_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")

    # Save uploaded file
    with open(audio_path, "wb") as f:
        f.write(await file.read())

    # Init transcriber
    transcriber = AudioTranscriber(
        language=language,
        model_type=model_type,
        whisper_model=whisper_model
    )

    # Output files
    json_output = os.path.join(RESULT_DIR, f"{file_id}.json")

    # Chunk-based diarization
    results = transcriber.process_audio(
        audio_path,
        json_output,
        use_full_audio=False     # always chunk
    )

    if not results:
        return JSONResponse({"error": "Diarization failed"}, status_code=500)

    return {
        "status": "success",
        "mode": "diarize",
        "json_file": f"/download/{file_id}.json",
        "text_file": f"/download/{file_id}.txt",
        "segments": results
    }


# -------------------------------------------------
#  🟩 Download Endpoint
# -------------------------------------------------
@app.get("/download/{filename}")
async def download_file(filename: str):
    path = os.path.join(RESULT_DIR, filename)
    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path, filename=filename)


# -------------------------------------------------
#  🟦 Run Server
# -------------------------------------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
