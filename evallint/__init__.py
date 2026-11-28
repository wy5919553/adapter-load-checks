# -*- coding: utf-8 -*-
"""evallint —— 给一份评测输出做三项体检：判分口径、作答模式、题集污染。

它不加载模型、不需要显卡，只读你手上已有的评测结果。
第四项「装法检查」是可选子命令，需要 peft。

用法：
    python -m evallint check result.json
    python -m evallint check result.jsonl --train train.jsonl
    python -m evallint installed --base <底座> --adapter <适配器>
"""

__version__ = "0.1.0"
