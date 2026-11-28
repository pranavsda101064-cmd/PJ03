# PJ03 Benchmarks

Measured: 2026-11-28T02:11:13.739119+00:00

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
- GPU clocks: graphics 915.0 MHz, memory 6001.0 MHz
- GPU now: util 12.0 percent, VRAM 634.0 MB, temp 53.0 C, power 11.09 W

## Perception

Source: D:\Hackthon\pj03\tests\data\messi5.jpg at [548, 342]
Pose backend: yolo

| Stage | Result |
|---|---|
| detect | 25.43 FPS, 39.33 ms mean (min 32.84, max 71.75) |
| track | 28.17 FPS, 35.5 ms mean (min 32.69, max 40.41) |
| face | 24.09 FPS, 41.51 ms mean (min 37.6, max 49.34) |
| pose | 20.32 FPS, 49.22 ms mean (min 45.65, max 52.93) |
| end_to_end | 2.19 FPS, 457.58 ms mean (min 375.31, max 548.4) |
| unique_track_ids | 4 |

- detect: CPU 40.9 percent, RAM 13950.9 MB, GPU util 34.0 percent, VRAM used 633.0 MB, temp 52.0 C, power 7.78 W
- track: CPU 65.6 percent, RAM 13940.3 MB, GPU util 29.0 percent, VRAM used 633.0 MB, temp 52.0 C, power 7.64 W
- face: CPU 37.6 percent, RAM 13948.2 MB, GPU util 36.0 percent, VRAM used 633.0 MB, temp 52.0 C, power 7.67 W
- pose: CPU 66.7 percent, RAM 13968.1 MB, GPU util 33.0 percent, VRAM used 622.0 MB, temp 52.0 C, power 7.75 W
- end_to_end: CPU 87.7 percent, RAM 14062.4 MB, GPU util 45.0 percent, VRAM used 754.0 MB, temp 52.0 C, power 8.33 W

## Brain

Text model: qwen2.5:3b, vision model: moondream:latest

### LLM

| Metric | Value |
|---|---|
| TTFT s | 0.393 |
| Tokens per second | 150.56 |
| Total s | 0.408 |
| VRAM baseline MB | 674 |
| VRAM text MB | 2359 |
| VRAM text used MB | 3033 |
| VRAM vision MB | 2284 |
| VRAM vision used MB | 2912 |
| Swap text to vision s | 3.572 |
| Swap vision to text s | 3.108 |

### STT

| Metric | Value |
|---|---|
| Audio s | 11.0 |
| Mean s | 6.288 |
| Real time factor | 0.572 |

Transcript: And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

### TTS

| Metric | Value |
|---|---|
| Audio s | 2.67 |
| Mean s | 1.129 |
| Real time factor | 0.423 |

### Memory

| Metric | Value |
|---|---|
| Items | 50 |
| Search mean ms | 27.07 |
| Search p95 ms | 29.21 |

### End to end

| Metric | Value |
|---|---|
| Speech end to audio ready s | 7.206 |
| STT s | 6.288 |
| LLM TTFT s | 0.584 |

Note: wall clock from speech end to first synthesized reply audio, Kokoro playback excluded

## Notes

- Numbers are measured on this machine only.
- Perception stages run on a repeated single still image, so tracking continuity is synthetic.
- Pose uses the configured backend, yolo by default, to avoid MediaPipe telemetry.
- Perception end_to_end checks the face every frame for measurement; production throttles face and pose, so live FPS is higher.
- VRAM deltas are measured after unloading models and waiting for release; baseline and used values are in benchmarks.json.
- STT, TTS, and end to end share the CPU with each other in one run, so latencies include some contention.
- End to end brain time is wall clock from speech end to first synthesized reply audio; loudspeaker playback is excluded.
