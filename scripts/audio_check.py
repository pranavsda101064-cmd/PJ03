"""List input devices and measure microphone capture levels."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import sounddevice as sd


def input_devices() -> list[tuple[int, str]]:
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            devices.append((index, str(device["name"])))
    return devices


def play_beep() -> None:
    sample_rate = 16000
    t = np.arange(int(0.25 * sample_rate)) / sample_rate
    tone = (0.25 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    try:
        sd.play(tone, sample_rate)
        sd.wait()
    except Exception:
        pass


def probe(device: int | None, seconds: float) -> dict:
    sample_rate = 16000
    play_beep()
    used_rate = sample_rate
    try:
        recording = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
        audio = np.asarray(recording, dtype=np.float32).reshape(-1)
    except Exception:
        try:
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
            used_rate = int(info.get("default_samplerate") or sample_rate)
            recording = sd.rec(
                int(seconds * used_rate),
                samplerate=used_rate,
                channels=1,
                dtype="float32",
                device=device,
            )
            sd.wait()
            audio = np.asarray(recording, dtype=np.float32).reshape(-1)
        except Exception as exc:
            return {"device": device, "error": str(exc)}
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    return {
        "device": device,
        "sample_rate": used_rate,
        "seconds": seconds,
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "verdict": "speech likely" if peak >= 0.02 else "very quiet",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check microphone levels")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="probe every input device")
    args = parser.parse_args(argv)

    devices = input_devices()
    print("Input devices:")
    for index, name in devices:
        print(f"  {index}: {name}")

    targets: list[int | None] = [args.device]
    if args.all:
        targets = [index for index, _ in devices][:8]
    elif args.device is None:
        targets = [None]

    results = []
    for target in targets:
        name = "default" if target is None else dict(devices).get(target, str(target))
        print(f"Recording {args.seconds}s on {name}. Speak after the beep.")
        results.append({"name": name, **probe(target, args.seconds)})
        time.sleep(0.2)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
