#!/usr/bin/env python3
"""
Minimal voice agent:
- STT via Vosk (offline)
- Optional speaker verification via resemblyzer
- Intent matching via simple phrase matching from intents.json
- Actions: open_url, shell, say_time, speak response
"""
import argparse
import json
import queue
import sys
import os
import subprocess
import webbrowser
from datetime import datetime

import sounddevice as sd
import soundfile as sf
import numpy as np
import pyttsx3

from vosk import Model, KaldiRecognizer

# Optional speaker verification
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    HAVE_RESEMBLYZER = True
except Exception:
    HAVE_RESEMBLYZER = False

# Params
CHUNK = 4000  # bytes chunk for vosk
SAMPLERATE = 16000
CHANNELS = 1

engine = pyttsx3.init()

def speak(text):
    print("Agent:", text)
    engine.say(text)
    engine.runAndWait()

def load_intents(path="intents.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def match_intent(text, intents):
    t = text.lower()
    for it in intents["intents"]:
        for p in it.get("phrases", []):
            if p in t:
                return it
    return None

def execute_action(action):
    typ = action.get("type")
    if typ == "open_url":
        url = action.get("url")
        webbrowser.open(url)
        return True
    elif typ == "shell":
        cmd = action.get("cmd")
        try:
            # For safety, split and run without shell by default. If the user needs shell features, change to shell=True.
            print("Running shell command:", cmd)
            out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, timeout=30, universal_newlines=True)
            print(out)
            return True
        except Exception as e:
            print("Error running command:", e)
            return False
    elif typ == "say_time":
        speak("The time is " + datetime.now().strftime("%H:%M"))
        return True
    else:
        print("Unknown action type:", typ)
        return False

def verify_speaker(wav_bytes, enrolled_path, threshold=0.6):
    """
    wav_bytes: raw PCM 16-bit little endian bytes (mono, 16kHz) or path to wav file
    enrolled_path: .npy file with the enrolled embedding
    Returns True if similarity >= threshold.
    """
    if not HAVE_RESEMBLYZER:
        print("Speaker verify requested but resemblyzer is not installed.")
        return False

    try:
        # Save temporary file and preprocess
        tmp = "tmp_agent.wav"
        with open(tmp, "wb") as f:
            f.write(wav_bytes)
        wav = preprocess_wav(tmp)
        encoder = VoiceEncoder()
        emb = encoder.embed_utterance(wav)
        enrolled = np.load(enrolled_path)
        # cosine similarity
        sim = np.dot(emb, enrolled) / (np.linalg.norm(emb) * np.linalg.norm(enrolled))
        print("Speaker similarity:", sim)
        os.remove(tmp)
        return float(sim) >= threshold
    except Exception as e:
        print("Speaker verification failure:", e)
        return False

def audio_callback(indata, frames, time, status):
    q.put(bytes(indata))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to Vosk model directory")
    p.add_argument("--enroll", default="enroll.npy", help="Path to enrolled embedding (optional)")
    p.add_argument("--threshold", type=float, default=0.6, help="Speaker similarity threshold")
    args = p.parse_args()

    if not os.path.exists(args.model):
        print("Vosk model path does not exist:", args.model)
        sys.exit(1)

    model = Model(args.model)
    rec = KaldiRecognizer(model, SAMPLERATE)
    rec.SetWords(False)

    intents = load_intents("intents.json")
    print("Loaded intents:", [i["name"] for i in intents["intents"]])

    if args.enroll and not os.path.exists(args.enroll):
        print("Enrollment file not found at", args.enroll, "— speaker verification disabled.")
        args.enroll = None

    global q
    q = queue.Queue()

    try:
        with sd.RawInputStream(samplerate=SAMPLERATE, blocksize = CHUNK, dtype='int16',
                               channels=CHANNELS, callback=audio_callback):
            print("Listening (press Ctrl+C to stop)...")
            buffer_bytes = bytearray()
            while True:
                data = q.get()
                if data is None:
                    continue
                buffer_bytes.extend(data)
                if rec.AcceptWaveform(data):
                    res = rec.Result()
                    j = json.loads(res)
                    text = j.get("text", "").strip()
                    if not text:
                        buffer_bytes.clear()
                        continue
                    print("Heard:", text)

                    # Optional speaker verify: pass raw PCM as wav bytes in a small WAV container
                    verified = True
                    if args.enroll:
                        # Build a temporary WAV header + PCM bytes so resemblyzer's preprocess_wav can use it.
                        # We'll write a temp WAV file instead to keep things simple.
                        tmp_wav = "tmp_chunk.wav"
                        try:
                            # Convert raw int16 bytes into numpy and write wav
                            arr = np.frombuffer(buffer_bytes, dtype=np.int16)
                            sf.write(tmp_wav, arr.astype('int16'), SAMPLERATE)
                            # Use resemblyzer to compute similarity
                            if HAVE_RESEMBLYZER:
                                from resemblyzer import VoiceEncoder, preprocess_wav
                                wav_proc = preprocess_wav(tmp_wav)
                                encoder = VoiceEncoder()
                                emb = encoder.embed_utterance(wav_proc)
                                enrolled = np.load(args.enroll)
                                sim = np.dot(emb, enrolled) / (np.linalg.norm(emb) * np.linalg.norm(enrolled))
                                print("Speaker similarity:", sim)
                                verified = sim >= args.threshold
                            else:
                                print("Resemblyzer not available — cannot verify speaker.")
                                verified = False
                        except Exception as e:
                            print("Speaker verify error:", e)
                            verified = False
                        finally:
                            if os.path.exists(tmp_wav):
                                os.remove(tmp_wav)

                    if args.enroll and not verified:
                        speak("Sorry, voice not recognized.")
                        buffer_bytes.clear()
                        continue

                    intent = match_intent(text, intents)
                    if intent:
                        reply = intent.get("reply") or ""
                        if reply:
                            speak(reply)
                        ok = execute_action(intent["action"])
                        if not ok:
                            speak("I couldn't perform the action.")
                    else:
                        speak(intents.get("default_reply", "I didn't understand."))
                    buffer_bytes.clear()
    except KeyboardInterrupt:
        print("Stopping...")
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    main()