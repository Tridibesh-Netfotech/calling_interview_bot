# telnyx

import os
import secrets
import base64
import json
from datetime import datetime
from fastapi import FastAPI, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
import asyncpg
import aiofiles
from dotenv import load_dotenv
from openai import OpenAI
import telnyx

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")
TELNYX_API_KEY = os.getenv("TELNYX_API_KEY")
TELNYX_PHONE_NUMBER = os.getenv("TELNYX_PHONE_NUMBER")
TELNYX_CONNECTION_ID = os.getenv("TELNYX_CONNECTION_ID")

UPLOAD_DIR = "recordings"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=OPENAI_API_KEY)
telnyx.api_key = TELNYX_API_KEY


@app.on_event("startup")
async def startup():
    app.state.db = await asyncpg.create_pool(DATABASE_URL)
    async with app.state.db.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS recordings (
                id SERIAL PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                recording_url TEXT,
                created_at TIMESTAMP NOT NULL,
                qa_data JSONB DEFAULT '[]'::jsonb,
                generated_questions JSONB DEFAULT '[]'::jsonb
            );
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS interview_data (
                id SERIAL PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                question TEXT,
                answer TEXT,
                created_at TIMESTAMP NOT NULL
            );
        """)


@app.on_event("shutdown")
async def shutdown():
    await app.state.db.close()


@app.get("/session")
async def get_session(language: str = "en"):
    candidate_id = secrets.token_hex(8)

    instructions = (
        "आप एक इंटरव्यूअर हैं। उम्मीदवार से केवल हिंदी में प्रश्न पूछें और सभी बातचीत हिंदी में करें।"
        if language == "hi"
        else "You are an interviewer. Ask questions in English and conduct the full interview in English."
    )

    body = {
        "model": "gpt-4o-realtime-preview",
        "voice": "alloy",
        "instructions": instructions,
    }

    try:
        async with httpx.AsyncClient() as client_http:
            r = await client_http.post(
                "https://api.openai.com/v1/realtime/sessions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            data = r.json()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    return JSONResponse({
        **data,
        "candidate_id": candidate_id,
        "language": language  
    })


@app.get("/get_next_question")
async def get_next_question(candidate_id: str, last_answer: str = None):
    if not last_answer:
        prompt = (
            "You are an AI recruiter. Start the interview with a short friendly greeting "
            "like 'Hi, nice to meet you!' and then follow up with your first interview question."
        )
    else:
        prompt = (
            f"You are an AI recruiter continuing a job interview. The candidate last said: '{last_answer}'. "
            "Acknowledge it politely (like 'Thanks for sharing!') and then ask the next relevant question."
        )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a friendly HR interviewer conducting an online interview."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
        )
        question = response.choices[0].message.content.strip()
        return {"question": question}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/save_qa")
async def save_question_answer(request: Request):
    try:
        data = await request.json()
        candidate_id = data.get("candidate_id")
        question = data.get("question")
        answer = data.get("answer")
        generated_questions = data.get("generated_questions", [])

        if not all([candidate_id, question, answer]):
            return JSONResponse({"error": "candidate_id, question, and answer are required"}, status_code=400)

        async with app.state.db.acquire() as conn:
            record = await conn.fetchrow(
                "SELECT id, qa_data, generated_questions FROM recordings WHERE candidate_id=$1 ORDER BY created_at DESC LIMIT 1",
                candidate_id
            )

            if record:
                qa_data = record["qa_data"] or []
                gen_questions = record["generated_questions"] or []
                qa_data.append({"question": question, "answer": answer})
                gen_questions.extend(generated_questions)

                await conn.execute(
                    "UPDATE recordings SET qa_data=$1, generated_questions=$2 WHERE id=$3",
                    json.dumps(qa_data),
                    json.dumps(gen_questions),
                    record["id"]
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO recordings (candidate_id, created_at, qa_data, generated_questions)
                    VALUES ($1, $2, $3, $4)
                    """,
                    candidate_id,
                    datetime.utcnow(),
                    json.dumps([{"question": question, "answer": answer}]),
                    json.dumps(generated_questions),
                )

        return JSONResponse({"status": "success"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/session/complete")
async def complete_session(request: Request):
    try:
        data = await request.json()
        recording_base64 = data.get("recording_base64")
        candidate_id = data.get("candidate_id") or secrets.token_hex(8)
        conversation = data.get("conversation", [])
        language = data.get("language", "en") 

        if not recording_base64:
            return JSONResponse({"error": "recording_base64 is required"}, status_code=400)

        recording_bytes = base64.b64decode(recording_base64)
        filename = f"{candidate_id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.wav"
        file_path = os.path.join(UPLOAD_DIR, filename)
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(recording_bytes)

        recording_url = f"http://localhost:8000/{UPLOAD_DIR}/{filename}"

        with open(file_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language,
                prompt=(
                    "यह हिंदी भाषण है। कृपया स्पष्ट हिंदी में ट्रांसक्राइब करें।"
                    if language == "hi"
                    else "This is English speech. Please transcribe accurately."
                )
            )

        transcribed_text = transcription.text.strip()

        qa_combined = []
        if conversation and isinstance(conversation, list):
            for item in conversation:
                q = item.get("question")
                a = item.get("answer")
                if q or a:
                    qa_combined.append({"question": q, "answer": a})

        qa_combined.append({
            "language": language,
            "transcription": transcribed_text
        })

        async with app.state.db.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO recordings (candidate_id, recording_url, created_at, qa_data)
                VALUES ($1, $2, $3, $4)
                """,
                candidate_id,
                recording_url,
                datetime.utcnow(),
                json.dumps(qa_combined),
            )

        return JSONResponse({
            "status": "success",
            "candidate_id": candidate_id,
            "recording_url": recording_url,
            "language": language,
            "transcription": transcribed_text,
            "conversation": qa_combined
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/call")
async def make_call(to: str = Query(...), language: str = "en"):
    try:
        call = telnyx.Call.create(
            connection_id=TELNYX_CONNECTION_ID,
            to=to,
            from_=TELNYX_PHONE_NUMBER,
            audio_url=f"https://api.telnyx.com/v2/calls/audio/{language}",
        )
        return {"status": "success", "call_id": call.id}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/telnyx/recording")
async def telnyx_recording(request: Request):
    data = await request.json()
    event_type = data.get("data", {}).get("event_type")
    payload = data.get("data", {}).get("payload", {})

    if event_type == "call.recording.saved":
        recording_url = payload.get("recording_urls", [])[0]
        candidate_number = payload.get("to", "unknown")

        async with app.state.db.acquire() as conn:
            await conn.execute(
                "INSERT INTO recordings (candidate_id, recording_url, created_at) VALUES ($1, $2, $3)",
                candidate_number,
                recording_url,
                datetime.utcnow(),
            )

    return JSONResponse({"status": "success"})


app.mount("/recordings", StaticFiles(directory=UPLOAD_DIR), name="recordings")
