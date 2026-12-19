
import os
import uuid
import threading
import subprocess
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

app = FastAPI(title="MetaGenius AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=DATA), name="outputs")

jobs = {}
model = None
lock = threading.Lock()


def get_model():
    global model
    with lock:
        if model is None:
            model = WhisperModel("base", device="cpu", compute_type="int8")
    return model


def command(args):
    result = subprocess.run(
        args, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def timestamp(seconds):
    ms = int(seconds * 1000)
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def make_srt(segments, start, end, path):
    lines = []
    number = 1

    for segment in segments:
        a = max(start, segment["start"])
        b = min(end, segment["end"])

        if b <= a:
            continue

        lines.extend([
            str(number),
            f"{timestamp(a-start)} --> {timestamp(b-start)}",
            segment["text"],
            ""
        ])
        number += 1

    path.write_text("\n".join(lines), encoding="utf-8")


def process_video(job_id, video_path, count, preferred, aspect):
    folder = video_path.parent

    try:
        jobs[job_id]["status"] = "transcribing"
        jobs[job_id]["message"] = "Transcribing video audio..."

        duration_text = command([
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path)
        ])

        total_duration = float(duration_text.strip())

        model = get_model()
        iterator, info = model.transcribe(
            str(video_path),
            vad_filter=True,
            beam_size=3
        )

        segments = [
            {
                "start": float(s.start),
                "end": float(s.end),
                "text": s.text.strip()
            }
            for s in iterator if s.text.strip()
        ]

        if not segments:
            raise RuntimeError("No clear speech detected in this video.")

        jobs[job_id]["status"] = "selecting"
        jobs[job_id]["message"] = "Finding candidate moments..."

        lengths = (
            [preferred] if preferred else [10, 15, 20, 30, 45, 60]
        )

        candidates = []

        for segment in segments:
            for length in lengths:
                start = max(0, segment["start"] - 1.5)
                end = min(total_duration, start + length)

                if end - start < 7:
                    continue

                group = [
                    s for s in segments
                    if s["end"] > start and s["start"] < end
                ]

                text = " ".join(s["text"] for s in group)
                words = text.lower().split()

                if not words:
                    continue

                score = min(len(words) / 30, 2)

                for word in [
                    "wow", "wait", "what", "why", "how",
                    "crazy", "amazing", "secret", "impossible",
                    "finally", "surprise", "insane"
                ]:
                    if word in text.lower():
                        score += 1

                score += text.count("?") * 0.5
                score += text.count("!") * 0.3

                candidates.append({
                    "start": start,
                    "end": end,
                    "score": score,
                    "text": text,
                    "segments": group
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        selected = []

        for item in candidates:
            overlaps = any(
                item["start"] < old["end"] and
                item["end"] > old["start"]
                for old in selected
            )

            if not overlaps:
                selected.append(item)

            if len(selected) >= count:
                break

        if not selected:
            raise RuntimeError("No suitable clips found.")

        results = []

        for index, item in enumerate(
            sorted(selected, key=lambda x: x["start"]), 1
        ):
            jobs[job_id]["message"] = (
                f"Creating clip {index} of {len(selected)}..."
            )

            filename = f"clip_{index}.mp4"
            subtitle = f"clip_{index}.srt"

            output = folder / filename
            srt_path = folder / subtitle

            if aspect == "9:16":
                vf = (
                    "scale=1080:1920:force_original_aspect_ratio=increase,"
                    "crop=1080:1920"
                )
            elif aspect == "1:1":
                vf = (
                    "scale=1080:1080:force_original_aspect_ratio=increase,"
                    "crop=1080:1080"
                )
            else:
                vf = (
                    "scale=1920:1080:force_original_aspect_ratio=decrease,"
                    "pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
                )

            command([
                "ffmpeg", "-y",
                "-ss", str(item["start"]),
                "-i", str(video_path),
                "-t", str(item["end"] - item["start"]),
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-c:a", "aac",
                "-movflags", "+faststart",
                str(output)
            ])

            make_srt(
                segments,
                item["start"],
                item["end"],
                srt_path
            )

            results.append({
                "title": f"Clip {index}",
                "start": round(item["start"], 1),
                "end": round(item["end"], 1),
                "duration": round(item["end"] - item["start"], 1),
                "hook": item["segments"][0]["text"],
                "transcript": item["text"][:700],
                "video_url": f"/outputs/{job_id}/{filename}",
                "subtitle_url": f"/outputs/{job_id}/{subtitle}"
            })

        jobs[job_id].update({
            "status": "complete",
            "message": "Clip creation completed.",
            "clips": results
        })

    except Exception as error:
        jobs[job_id].update({
            "status": "error",
            "message": str(error)
        })


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    clip_count: int = Form(8),
    preferred_length: str = Form("auto"),
    aspect_ratio: str = Form("9:16"),
    style: str = Form("High energy")
):
    if not video.filename:
        raise HTTPException(400, "No video selected.")

    if clip_count < 5 or clip_count > 10:
        raise HTTPException(400, "Choose between 5 and 10 clips.")

    if preferred_length != "auto":
        try:
            preferred = int(preferred_length)
            if preferred not in [10, 20, 30, 45, 60]:
                raise ValueError()
        except ValueError:
            raise HTTPException(400, "Invalid clip duration.")
    else:
        preferred = None

    if aspect_ratio not in ["9:16", "16:9", "1:1"]:
        raise HTTPException(400, "Invalid video format.")

    job_id = str(uuid.uuid4())
    folder = DATA / job_id
    folder.mkdir(parents=True)

    video_path = folder / "original_video"
    size = 0

    try:
        with video_path.open("wb") as destination:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)

                if size > 2 * 1024 * 1024 * 1024:
                    raise HTTPException(413, "Video exceeds 2 GB limit.")

                destination.write(chunk)
    except Exception:
        if folder.exists():
            import shutil
            shutil.rmtree(folder)
        raise

    jobs[job_id] = {
        "status": "queued",
        "message": "Video received.",
        "clips": []
    }

    background_tasks.add_task(
        process_video,
        job_id,
        video_path,
        clip_count,
        preferred,
        aspect_ratio
    )

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found.")
    return jobs[job_id]


@app.get("/")
def home():
    return {"message": "MetaGenius AI backend is running."}
