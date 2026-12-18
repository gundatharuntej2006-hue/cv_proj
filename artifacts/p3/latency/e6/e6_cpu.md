**E6 latency, CPU** - CPU AMD Ryzen 7 8845HS w/ Radeon 780M Graphics; RAM 16.4 GB; GPU none (CUDA disabled); Windows 11

C01 version `v1`, pipeline commit `67ec4351688e38a98ed5fc49742ba406704b6e07`.

| Stage | Median (ms) | p95 (ms) | n |
|---|---:|---:|---:|
| standardise | 12 | 16 | 100 |
| gate | 879 | 979 | 100 |
| segment | 0 | 0 | 100 |
| classify | 2331 | 2512 | 100 |
| detect | 144 | 169 | 100 |
| explain | 3788 | 4114 | 100 |
| total | 7132 | 7772 | 100 |
| wall-clock (cross-check) | 7164 | 7804 | 100 |

Target < 10 s per image (median): **PASS** (median 7.16 s, larger of pipeline total and wall-clock; p95 total 7.77 s). 100 development images after 3 warm-up images; 1 not analysed (rejected/unreadable).
Peak process memory: 3.12 GB.
