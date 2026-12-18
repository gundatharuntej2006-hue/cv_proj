**E6 latency, GPU** - CPU AMD Ryzen 7 8845HS w/ Radeon 780M Graphics; RAM 16.4 GB; GPU NVIDIA GeForce RTX 4050 Laptop GPU; Windows 11

C01 version `v1`, pipeline commit `67ec4351688e38a98ed5fc49742ba406704b6e07`.

| Stage | Median (ms) | p95 (ms) | n |
|---|---:|---:|---:|
| standardise | 11 | 13 | 100 |
| gate | 28 | 31 | 100 |
| segment | 0 | 0 | 100 |
| classify | 154 | 176 | 100 |
| detect | 48 | 62 | 100 |
| explain | 376 | 413 | 100 |
| total | 626 | 670 | 100 |
| wall-clock (cross-check) | 657 | 702 | 100 |

Target < 2 s per image (median): **PASS** (median 0.66 s, larger of pipeline total and wall-clock; p95 total 0.67 s). 100 development images after 3 warm-up images; 1 not analysed (rejected/unreadable).
