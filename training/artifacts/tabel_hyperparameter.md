| Parameter | Nilai |
|---|---|
| Backbone Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Backend | `Transformers + PEFT + BitsAndBytes` |
| Quantization | `4-bit NF4 (QLoRA)` |
| max_seq_length | `2048` |
| LoRA r / alpha | `16 / 16` |
| LoRA target_modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| LoRA dropout / bias | `0.0 / none` |
| learning_rate | `0.0002` |
| lr_scheduler_type | `cosine` |
| warmup_ratio | `0.05` |
| num_train_epochs | `1` |
| per_device_train_batch_size | `1` |
| gradient_accumulation_steps | `8` |
| Effective batch size | `8` |
| Optimizer | `paged_adamw_8bit` |
| weight_decay | `0.01` |
| train_on_responses_only | `True` |
| Precision | `bf16` |
| Seed | `42` |
| luar_topik_oversample_factor | `1` |
