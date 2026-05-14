import os
import json
import tempfile
from datetime import timedelta
from typing import List, Dict

import whisper
import torch
from pydub import AudioSegment

from pyannote.audio import Pipeline

# ============================
# CONFIG
# ============================
HF_TOKEN = "PASTE_YOUR_HUGGINGFACE_TOKEN_HERE"
WHISPER_MODEL = "medium"   # tiny | base | small | medium | large | large-v3

# ============================
# UTILS
# ============================
def seconds_to_time(sec: float) -> str:
    return str(timedelta(seconds=round(sec, 2)))

def extract_audio_segment(
    audio: AudioSegment,
    start_sec: float,
    end_sec: float
) -> AudioSegment:
    return audio[start_sec * 1000 : end_sec * 1000]

# ============================
# MAIN CLASS
# ============================
class WhisperDiarizationTranscriber:
    def __init__(self):
        print("🔄 Loading Whisper model...")
        self.whisper_model = whisper.load_model(WHISPER_MODEL)
        print("✅ Whisper loaded")

        print("🔄 Loading Diarization model...")
        self.diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization",
            use_auth_token=HF_TOKEN
        )
        print("✅ Diarization model loaded")

    # ============================
    # DIARIZATION
    # ============================
    def diarize(self, audio_path: str):
        print("🗣️ Running speaker diarization...")
        return self.diarization_pipeline(audio_path)

    # ============================
    # TRANSCRIPTION
    # ============================
    def transcribe_segment(self, audio_segment: AudioSegment) -> Dict:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = tmp.name
            audio_segment.export(temp_path, format="wav")

        try:
            result = self.whisper_model.transcribe(
                temp_path,
                fp16=torch.cuda.is_available()
            )
            return {
                "text": result["text"].strip(),
                "language": result.get("language", "unknown")
            }
        finally:
            os.remove(temp_path)

    # ============================
    # FULL PIPELINE
    # ============================
    def process(self, audio_path: str, output_file="result.json"):
        audio = AudioSegment.from_file(audio_path)

        diarization = self.diarize(audio_path)

        results = []
        idx = 0

        print("🎙️ Transcribing speaker segments...")
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segment_audio = extract_audio_segment(
                audio,
                turn.start,
                turn.end
            )

            transcription = self.transcribe_segment(segment_audio)

            results.append({
                "chunk_id": idx,
                "speaker": speaker,
                "start_time": seconds_to_time(turn.start),
                "end_time": seconds_to_time(turn.end),
                "duration": round(turn.end - turn.start, 2),
                "language": transcription["language"],
                "text": transcription["text"],
                "model": f"whisper-{WHISPER_MODEL}"
            })

            preview = transcription["text"][:60]
            print(f"✔ {speaker}: {preview}")
            idx += 1

        self.save(results, output_file)
        self.print_summary(results)

        return results

    # ============================
    # SAVE OUTPUT
    # ============================
    def save(self, results: List[Dict], output_file: str):
        meta = {
            "total_segments": len(results),
            "speakers": list(set(r["speaker"] for r in results)),
            "languages_detected": list(set(r["language"] for r in results)),
            "model": f"whisper-{WHISPER_MODEL}"
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "metadata": meta,
                    "segments": results
                },
                f,
                indent=2,
                ensure_ascii=False
            )

        txt_file = output_file.replace(".json", ".txt")
        with open(txt_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(
                    f"[{r['speaker']}] "
                    f"{r['start_time']} - {r['end_time']} "
                    f"({r['language']})\n"
                    f"{r['text']}\n\n"
                )

        print(f"💾 Saved JSON → {output_file}")
        print(f"💾 Saved TXT  → {txt_file}")

    # ============================
    # SUMMARY
    # ============================
    def print_summary(self, results):
        print("\n" + "=" * 60)
        print("📊 TRANSCRIPTION SUMMARY")
        print("=" * 60)
        print(f"Segments       : {len(results)}")
        print(f"Speakers       : {set(r['speaker'] for r in results)}")
        print(f"Languages      : {set(r['language'] for r in results)}")
        print(f"Model          : whisper-{WHISPER_MODEL}")
        print("=" * 60)

# ============================
# CLI
# ============================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Auto language detection + multilingual transcription + speaker diarization"
    )
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", default="transcription.json")

    args = parser.parse_args()

    transcriber = WhisperDiarizationTranscriber()
    transcriber.process(args.audio, args.output)






























