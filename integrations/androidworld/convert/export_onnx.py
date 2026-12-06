"""Export the checkpoint (safetensors + tokenizer + config in one folder) to a float32 ONNX file, CPU only.
Usage: python export_onnx.py <hf_checkpoint_dir> <out.onnx>
This is the first step of the route that produced the GGUF used in our live runs (ONNX, then an ONNX-to-GGUF converter; see README)."""
import os, sys
os.environ.update(CUDA_VISIBLE_DEVICES="")
import torch
torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ck, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(ck)
model = AutoModelForSequenceClassification.from_pretrained(ck, dtype=torch.float32).eval()
s = tok("task: x | screen: y", "candidate: z", padding="max_length", truncation=True, max_length=64, return_tensors="pt")
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
torch.onnx.export(W(model), (s["input_ids"], s["attention_mask"]), out, input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                  opset_version=17, dynamo=False)
print("exported", os.path.getsize(out))
