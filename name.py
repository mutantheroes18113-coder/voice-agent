#!/usr/bin/env python3
"""
Enroll your voice (optional). Records a short clip and saves a speaker embedding to a .npy file.
Requires: resemblyzer, torch, sounddevice, soundfile
"""
import argparse
import sounddevice as sd
import soundfile as sf
import numpy as np
import sys
import os

try:
    from resemblyzer import VoiceEncoder, preprocess_wav
except Exception as e:
    print("resemblyzer (and its dependencies) are required for enrollment. Install optional requirements.", e)
    sys.exit(1)

def record(seconds, samplerate, filename):
    print(f"Recording {seconds} seconds — speak naturally...")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype='float32')
    sd.wait()
    sf.write(filename, audio, samplerate)
    print("Saved sample to", filename)
    return filename

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="enroll.npy", help="Where to save the embedding")
    p.add_argument("--seconds", type=int, default=6)
    p.add_argument("--tmp", default="enroll.wav")
    args = p.parse_args()

    samplerate = 16000
    wav = record(args.seconds, samplerate, args.tmp)
    encoder = VoiceEncoder()
    wav_processed = preprocess_wav(wav)
    embedding = encoder.embed_utterance(wav_processed)
    np.save(args.out, embedding)
    print("Saved embedding to", args.out)
    os.remove(args.tmp)

if __name__ == "__main__":
    main()