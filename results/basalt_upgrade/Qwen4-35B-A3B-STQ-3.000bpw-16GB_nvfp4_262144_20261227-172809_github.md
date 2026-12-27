### Qwen4-35B-A3B-STQ-3.000bpw-16GB (nvfp4 KV) - Basalt-RTX40-v0.3.12

Measured on **NVIDIA GeForce RTX 4080** (320 W), `262144` context, 3 passes.
Build: `691ed90326` | CUDA `13.0.88` | Driver `610.88`

| Metric | Mean (tok/s) | +/- SD | Passes | Draft Accept % | Draft Len | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Prompt processing 8K (pp8192) | 7411.7 | 13.2 | 2 | - | - | Warm passes 2-3 (cold pass 1: 5364.8) |
| Prompt processing 16K (pp16384) | 9233.7 | 0 | 3 | - | - | All 3 passes |
| Prompt processing 32K (pp32768) | 9208.6 | 1.2 | 3 | - | - | All 3 passes |
| Chat reply speed (tg conv) | 240.2 | 9.5 | 3 | 59.2 | 2.78 | All 3 passes |
| Structured/JSON speed (tg struct) | 535.3 | 8.2 | 3 | 94 | 6.93 | All 3 passes |
| Long-form writing speed (tg prose) | 195.3 | 5.3 | 3 | 51.1 | 1.96 | All 3 passes |
