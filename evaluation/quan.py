import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchao.quantization import Int4WeightOnlyConfig, Quantizer

# -----------------------------
# 1️⃣ 选择 Hugging Face 模型
# -----------------------------
model_id = "Qwen/Qwen3-0.6B"  # 可改为其他模型，如 "meta-llama/Llama-2-7b-hf"

# 加载模型和 tokenizer
print(f"Loading model {model_id}...")
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(model_id)
from torchao.quantization import Int4WeightOnlyConfig, quantize_
quantize_(model, Int4WeightOnlyConfig(group_size=32, use_hqq=True,  ))
# # -----------------------------
# # 2️⃣ 配置 TorchAO 量化参数
# # -----------------------------
# quant_config = Int4WeightOnlyConfig(
#     group_size=128,        # 通常为 32 或 128
#     use_hqq=False,         # 设为 True 使用 HQQ（高质量量化）
#     preserve_zero=False,   # 是否保持零点
# )

# quantizer = Quantizer(quant_config)

# # -----------------------------
# # 3️⃣ 执行量化
# # -----------------------------
# print("Quantizing model with TorchAO...")
# quantized_model = quantizer.quantize(model.eval())

# # -----------------------------
# # 4️⃣ 测试推理
# # -----------------------------
# prompt = "Hello, how are you today?"
# inputs = tokenizer(prompt, return_tensors="pt")

# with torch.no_grad():
#     output = quantized_model.generate(**inputs, max_new_tokens=20)

# print("Generated text:")
# print(tokenizer.decode(output[0], skip_special_tokens=True))

# # -----------------------------
# # 5️⃣ 保存量化模型
# # -----------------------------
# save_dir = "./Qwen-tc"
# quantized_model.save_pretrained(save_dir)
# tokenizer.save_pretrained(save_dir)
# print(f"✅ 量化模型已保存到: {save_dir}")

# # -----------------------------
# # 6️⃣ 重新加载并验证
# # -----------------------------
# print("Reloading quantized model...")
# loaded_model = AutoModelForCausalLM.from_pretrained(save_dir, torch_dtype=torch.float16)
# loaded_model.eval()

# with torch.no_grad():
#     out2 = loaded_model.generate(**inputs, max_new_tokens=20)

# print("Reloaded model output:")
# print(tokenizer.decode(out2[0], skip_special_tokens=True))
