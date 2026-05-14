# Audio Transcription Tool

A web-based application for transcribing audio files to text using multiple transcription engines (Google Speech Recognition and OpenAI Whisper).

## Features

- **Multiple Transcription Engines**: Support for Google Speech Recognition and OpenAI Whisper models
- **Language Support**: Transcribe audio in various languages (e.g., en-US, es-ES, etc.)
- **Audio Processing**: Uses pydub for audio handling and processing
- **Speaker Diarization**: pyannote support for identifying different speakers
- **FastAPI Backend**: High-performance REST API with CORS support
- **Web Frontend**: User-friendly interface for uploading and transcribing audio files
- **Result Storage**: Automatic storage of transcription results

## Project Structure

```
audio/
├── main.py              # FastAPI application and API endpoints
├── transcriber.py       # Audio transcription logic
├── whisper.py          # Whisper model integration
├── frontend/
│   └── index.html      # Web interface
├── uploads/            # Temporary storage for uploaded audio files
├── results/            # Storage for transcription results
├── req.txt             # Python dependencies
└── README.md           # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. Clone or download this project
2. Install dependencies:
```bash
pip install -r req.txt
```

3. Run the application:
```bash
python main.py
```

The server will start on `http://localhost:8000`

## API Endpoints

### POST `/transcribe`
Transcribe an audio file

**Parameters:**
- `file` (UploadFile): Audio file to transcribe
- `language` (str): Language code (default: "en-US")
- `model_type` (str): Transcription engine - "google" or "whisper" (default: "google")
- `whisper_model` (str): Whisper model size - "base", "small", "medium", "large" (default: "base")
- `full_audio` (bool): Process full audio or chunks (default: False)

**Response:**
JSON object with transcription results

### GET `/`
Serves the frontend web interface

## Usage

1. Open a browser and navigate to `http://localhost:8000`
2. Select an audio file
3. Choose transcription settings:
   - Language
   - Transcription engine (Google or Whisper)
   - Whisper model size (if applicable)
4. Click "Transcribe"
5. View and download the results

## Dependencies

- **fastapi** - Web framework
- **uvicorn** - ASGI server
- **pydub** - Audio processing
- **speechrecognition** - Google Speech Recognition API
- **whisper** - OpenAI Whisper transcription
- **numpy** - Numerical computations
- **pyannote** - Speaker diarization

See `req.txt` for complete dependencies and versions.

## File Handling

- Uploaded files are stored in the `uploads/` directory
- Transcription results are saved in the `results/` directory
- Files are automatically cleaned up after processing

## Configuration

CORS is enabled for all origins. Modify the CORS settings in `main.py` if needed:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## Notes

- For production deployment, restrict CORS origins to your domain
- Consider implementing authentication for the API
- Adjust upload file size limits as needed
- Larger Whisper models provide better accuracy but require more computational resources

## License

[Add your license information here]

## Support

For issues or questions, please check the code documentation or contact the development team.
