import sys
print("python", sys.version.split()[0])
try:
    import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
except Exception as e:
    print("torch MISSING", e)
try:
    import transformers; print("transformers", transformers.__version__)
except Exception as e:
    print("transformers MISSING", e)
try:
    import peft; print("peft", peft.__version__)
except Exception as e:
    print("peft MISSING", e)
try:
    import accelerate; print("accelerate", accelerate.__version__)
except Exception as e:
    print("accelerate MISSING", e)
