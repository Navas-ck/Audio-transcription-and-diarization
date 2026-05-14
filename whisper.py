import os
import json
import whisper
import tempfile
from datetime import timedelta
from typing import List, Dict, Any
from pydub import AudioSegment
from pydub.silence import split_on_silence


SUPPORTED_LANGUAGES = {
    'ml-IN': 'malayalam',
    'en-US': 'english',
    'hi-IN': 'hindi',
    'ta-IN': 'tamil',
    'te-IN': 'telugu',
    'kn-IN': 'kannada'
}


class WhisperLargeV3:
    def __init__(self, language='en-US'):
        self.language = language

        print("🔄 Loading Whisper **large-v3** model...")
        self.model = whisper.load_model("large-v3")
        print("✅ Whisper large-v3 loaded successfully!")

    # ------------------------------------------------------
    # Convert to WAV
    # ------------------------------------------------------
    def convert_to_wav(self, audio_path: str):
        if audio_path.lower().endswith(".wav"):
            return audio_path

        audio = AudioSegment.from_file(audio_path)
        wav_path = audio_path.rsplit(".", 1)[0] + "_converted.wav"
        audio.export(wav_path, format="wav")
        print(f"✓ Converted to WAV: {wav_path}")
        return wav_path

    # ------------------------------------------------------
    # Full Audio Transcription (Highly Recommended)
    # ------------------------------------------------------
    def transcribe_full(self, audio_path: str) -> list:
        whisper_lang = SUPPORTED_LANGUAGES.get(self.language, None)

        print("\n🎧 Transcribing full audio with Whisper large-v3...")

        result = self.model.transcribe(
            audio_path,
            language=whisper_lang,
            fp16=False
        )

        output = []
        for i, seg in enumerate(result.get("segments", [])):
            output.append({
                "chunk_id": i,
                "speaker": f"Speaker_{i % 2 + 1}",
                "start_time": str(timedelta(seconds=round(seg['start'], 2))),
                "end_time": str(timedelta(seconds=round(seg['end'], 2))),
                "duration": round(seg['end'] - seg['start'], 2),
                "text": seg["text"].strip(),
                "language": self.language,
                "model": "whisper-large-v3"
            })

        return output

    # ------------------------------------------------------
    # Silence-based chunking (optional diarization)
    # ------------------------------------------------------
    def split_audio(self, wav_file):
        audio = AudioSegment.from_wav(wav_file)
        return split_on_silence(audio,
                                min_silence_len=800,
                                silence_thresh=-35,
                                keep_silence=400)

    def transcribe_chunks(self, audio_path: str):
        wav_file = self.convert_to_wav(audio_path)
        chunks = self.split_audio(wav_file)

        results = []
        current_time = 0

        for i, chunk in enumerate(chunks):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                chunk.export(tmp.name, format="wav")
                temp_path = tmp.name

            duration = len(chunk) / 1000
            whisper_lang = SUPPORTED_LANGUAGES.get(self.language, None)

            res = self.model.transcribe(temp_path, fp16=False, language=whisper_lang)

            results.append({
                "chunk_id": i,
                "speaker": f"Speaker_{i % 2 + 1}",
                "start_time": str(timedelta(seconds=round(current_time, 2))),
                "end_time": str(timedelta(seconds=round(current_time + duration, 2))),
                "duration": round(duration, 2),
                "text": res["text"].strip(),
                "language": self.language,
                "model": "whisper-large-v3"
            })

            current_time += duration
            os.unlink(temp_path)

        return results

    # ------------------------------------------------------
    # Save output
    # ------------------------------------------------------
    def save_output(self, results, filename="output.json"):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        text_file = filename.replace(".json", ".txt")
        with open(text_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(f"[{r['speaker']}] {r['start_time']} - {r['end_time']}\n")
                f.write(r['text'] + "\n\n")

        print(f"\n✓ Saved JSON → {filename}")
        print(f"✓ Saved TXT  → {text_file}")


# =====================================================
# SIMPLE RUNNER
# =====================================================
if __name__ == "__main__":
    audio = input("Enter audio file path: ").strip()
    lang = input("Language (default en-US): ").strip() or "en-US"

    whisperer = WhisperLargeV3(language=lang)

    print("\n1. Full audio transcription (recommended)")
    print("2. Chunk-based transcription (better diarization)")
    mode = input("Choose option (1/2): ").strip()

    if mode == "2":
        results = whisperer.transcribe_chunks(audio)
    else:
        results = whisperer.transcribe_full(audio)

    whisperer.save_output(results, "large_v3_output.json")
    print("\n🎉 Done!")
