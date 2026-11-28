# PJ03 Benchmarks

Measured: 2026-11-28T01:42:14.185557+00:00

## Environment

| Field | Value |
|---|---|
| OS | Windows-11-10.0.26300-SP0 |
| CPU | AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD |
| Cores | 8 physical / 16 logical |
| RAM MB | 32175.1 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU |
| VRAM total MB | 4096.0 |
| Driver | 596.36 |
| CUDA | 13.2 |

## Power and clocks

- nvpmodel: None
- battery: {'percent': 80, 'plugged': True}
- GPU clocks: graphics 210.0 MHz, memory 405.0 MHz
- GPU now: util 13.0 percent, VRAM 657.0 MB, temp 51.0 C, power 6.49 W

## Perception

Source: D:\Hackthon\pj03\tests\data\messi5.jpg at [548, 342]
Pose backend: yolo

| Stage | Result |
|---|---|
| detect | 57.09 FPS, 17.52 ms mean (min 16.09, max 18.88) |
| track | 57.78 FPS, 17.31 ms mean (min 16.16, max 18.61) |
| face | 24.77 FPS, 40.38 ms mean (min 37.44, max 47.68) |
| pose | 21.55 FPS, 46.4 ms mean (min 43.56, max 51.22) |
| end_to_end | 3.28 FPS, 305.1 ms mean (min 270.93, max 405.64) |
| unique_track_ids | 4 |

- detect: CPU 26.1 percent, RAM 14102.1 MB, GPU util 28.0 percent, VRAM used 826.0 MB, temp 52.0 C, power 17.91 W
- track: CPU 23.4 percent, RAM 14110.6 MB, GPU util 28.0 percent, VRAM used 826.0 MB, temp 52.0 C, power 17.91 W
- face: CPU 28.3 percent, RAM 14084.9 MB, GPU util 6.0 percent, VRAM used 826.0 MB, temp 52.0 C, power 13.35 W
- pose: CPU 56.1 percent, RAM 14088.1 MB, GPU util 6.0 percent, VRAM used 826.0 MB, temp 52.0 C, power 13.62 W
- end_to_end: CPU 66.2 percent, RAM 14135.6 MB, GPU util 4.0 percent, VRAM used 826.0 MB, temp 53.0 C, power 13.77 W

## Brain

Text model: qwen2.5:3b, vision model: moondream:latest

### LLM

| Metric | Value |
|---|---|
| TTFT s | 0.35 |
| Tokens per second | 152.57 |
| Total s | 0.365 |
| VRAM baseline MB | 826 |
| VRAM text MB | 2423 |
| VRAM text used MB | 3249 |
| VRAM vision MB | 2280 |
| VRAM vision used MB | 3093 |
| Swap text to vision s | 3.965 |
| Swap vision to text s | 3.266 |

### STT

| Metric | Value |
|---|---|
| Audio s | 11.0 |
| Mean s | 6.306 |
| Real time factor | 0.573 |

Transcript: And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

### TTS

| Metric | Value |
|---|---|
| Audio s | 2.67 |
| Mean s | 1.266 |
| Real time factor | 0.475 |

### Memory

| Metric | Value |
|---|---|
| Items | 50 |
| Search mean ms | 27.54 |
| Search p95 ms | 30.58 |

### End to end

| Metric | Value |
|---|---|
| Speech end to audio ready s | 7.266 |
| STT s | 6.306 |
| LLM TTFT s | 0.376 |

Note: wall clock from speech end to first synthesized reply audio, Kokoro playback excluded

## Notes

- Numbers are measured on this machine only.
- Perception stages run on a repeated single still image, so tracking continuity is synthetic.
- Pose uses the configured backend, yolo by default, to avoid MediaPipe telemetry.
- Perception end_to_end checks the face every frame for measurement; production throttles face and pose, so live FPS is higher.
- VRAM deltas are measured after unloading models and waiting for release; baseline and used values are in benchmarks.json.
- STT, TTS, and end to end share the CPU with each other in one run, so latencies include some contention.
- End to end brain time is wall clock from speech end to first synthesized reply audio; loudspeaker playback is excluded.
