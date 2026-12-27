### Qwen4-35B-A3B-STQ-3.000bpw-16GB (nvfp4 KV) - Basalt-RTX40-v0.3.19

Measured on **NVIDIA GeForce RTX 4080** (320 W), `262144` context, 3 passes.
Build: `1ed0b395ed` | CUDA `13.0.88` | Driver `610.88`

| Metric | Mean (tok/s) | +/- SD | Passes | Draft Accept % | Draft Len | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Prompt processing 8K (pp8192) | 7887.6 | 0 | 2 | - | - | Warm passes 2-3 (cold pass 1: 5473.8) |
| Prompt processing 16K (pp16384) | 9821 | 17 | 3 | - | - | All 3 passes |
| Prompt processing 32K (pp32768) | 9873.5 | 11.9 | 3 | - | - | All 3 passes |
| Chat reply speed (tg conv) | 270.3 | 15.5 | 3 | 61.5 | 2.96 | All 3 passes |
| Structured/JSON speed (tg struct) | 601.8 | 5.9 | 3 | 93.5 | 6.9 | All 3 passes |
| Long-form writing speed (tg prose) | 220.8 | 10.9 | 3 | 52.5 | 2.25 | All 3 passes |
