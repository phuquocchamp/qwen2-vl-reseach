# scripts/inference_test.py
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_PATH = "./models/qwen2-vl-2b"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,  # MPS works best with fp16
    device_map=DEVICE,
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "./resources/images/sample.jpg"},
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
).to(DEVICE)

with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=512)
output = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
print(output)
