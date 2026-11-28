# PJ03 Benchmarks

Measured: 2026-11-28T00:19:26.733183+00:00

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
- GPU clocks: graphics 525.0 MHz, memory 810.0 MHz
- GPU now: util 38.0 percent, VRAM 3316.0 MB, temp 47.0 C, power 7.05 W

## Perception

Source: D:\Hackthon\pj03\tests\data\messi5.jpg at [548, 342]

| Stage | Result |
|---|---|
| detect | 51.93 FPS, 19.26 ms mean (min 16.34, max 29.2) |
| track | 50.28 FPS, 19.89 ms mean (min 18.65, max 22.42) |
| face | 25.4 FPS, 39.36 ms mean (min 38.51, max 40.12) |
| pose | 36.14 FPS, 27.67 ms mean (min 26.05, max 29.68) |
| end_to_end | 6.46 FPS, 154.81 ms mean (min 151.0, max 163.89) |
| unique_track_ids | 4 |

- detect: CPU 28.9 percent, RAM 14726.9 MB, GPU util 19.0 percent, VRAM used 3486.0 MB, temp 49.0 C, power 13.77 W
- track: CPU 21.1 percent, RAM 14703.2 MB, GPU util 35.0 percent, VRAM used 3486.0 MB, temp 49.0 C, power 18.73 W
- face: CPU 23.0 percent, RAM 14704.7 MB, GPU util 16.0 percent, VRAM used 3485.0 MB, temp 49.0 C, power 13.45 W
- pose: CPU 15.6 percent, RAM 14710.2 MB, GPU util 16.0 percent, VRAM used 3485.0 MB, temp 49.0 C, power 13.45 W
- end_to_end: CPU 22.6 percent, RAM 14725.1 MB, GPU util 18.0 percent, VRAM used 3485.0 MB, temp 49.0 C, power 14.1 W

## Brain

Text model: qwen2.5:3b, vision model: moondream:latest

### LLM

| Metric | Value |
|---|---|
| TTFT s | 0.362 |
| Tokens per second | 71.82 |
| Total s | 0.391 |
| VRAM baseline MB | 1126 |
| VRAM text MB | 2359 |
| VRAM text used MB | 3485 |
| VRAM vision MB | 2279 |
| VRAM vision used MB | 3406 |
| Swap text to vision s | 3.588 |
| Swap vision to text s | 3.07 |

### STT

| Metric | Value |
|---|---|
| Audio s | 11.0 |
| Mean s | 6.01 |
| Real time factor | 0.546 |

Transcript: And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

### TTS

| Metric | Value |
|---|---|
| Audio s | 2.67 |
| Mean s | 1.119 |
| Real time factor | 0.42 |

### Memory

| Metric | Value |
|---|---|
| Items | 50 |
| Search mean ms | 27.82 |
| Search p95 ms | 33.52 |

### End to end

| Metric | Value |
|---|---|
| Speech end to audio ready s | 6.96 |
| STT s | 6.01 |
| LLM TTFT s | 0.508 |

Note: wall clock from speech end to first synthesized reply audio, Kokoro playback excluded

## Notes

- Numbers are measured on this machine only.
- Perception stages run on a repeated single still image, so tracking continuity is synthetic.
- Perception end_to_end checks the face every frame for measurement; production throttles face and pose, so live FPS is higher.
- VRAM deltas are measured after unloading models and waiting for release; baseline and used values are in benchmarks.json.
- STT, TTS, and end to end share the CPU with each other in one run, so latencies include some contention.
- End to end brain time is wall clock from speech end to first synthesized reply audio; loudspeaker playback is excluded.
