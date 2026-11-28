# -*- coding: utf-8 -*-
"""evallint 的核心检查：判分一致性、模式率、疑似污染。

设计原则：
 1. 只吃数据，不加载模型（装法检查在 installed.py，要 peft 才用）；
 2. 每条判据都写成"能给出对/错"的形式，不做模糊评分；
 3. 输出既给人看，也给 CI 吃（返回码）。
"""
from __future__ import annotations

import json
import re
from collections import Counter

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
ARITH_RE = re.compile(r"\d\s*[+\-*/×÷]\s*\d")
ANSWER_LINE_RE = re.compile(r"答案\s*[:：]\s*(.+)$", re.MULTILINE)
# 答案行末尾的句读：模型写「答案：853.」「答案：853。」很常见，末数口径读得到、
# 严格口径读不到，会把一条对的答案判成错（2026-11-25 在 InternLM2 上踩到，97.5% 带句点）。
_TAIL_PUNCT_RE = re.compile(r"[\s。．.，,；;！!？?、]+$")
# 差一个字的写法：「答案是：8」「答：8」。判分器一般只认「答案：」，所以它们不算答案行；
# 但覆盖率低时必须能把它们数出来，否则读报告的人会以为模型压根没写。
NEAR_ANSWER_RE = re.compile(r"(?:答案\s*是|答)\s*[:：]")
STEP_WORDS = ("第一步", "第二步", "步骤", "先算", "再算", "然后")


# ---------------------------------------------------------------- 读数据
def load_records(path):
    """支持两种格式：评测 json（含 details）、以及逐行 jsonl。

    utf-8-sig：Windows 上用 Out-File / Excel 另存会带 BOM，按 utf-8 读首个键就废了。
    """
    if path.endswith(".json"):
        with open(path, encoding="utf-8-sig") as f:
            blob = json.load(f)
        if isinstance(blob, dict) and "details" in blob:
            return list(blob["details"])
        if isinstance(blob, list):
            return blob
        raise ValueError("json 里既没有 details 也不是列表：%s" % path)
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_train_texts(paths):
    """训练集/题库：jsonl 取题干列，纯文本按行取。读不了时抛出带文件名的 OSError。"""
    out = []
    for t in paths:
        try:
            recs = load_records(t)
        except Exception:                           # noqa: BLE001
            try:
                with open(t, encoding="utf-8-sig") as f:
                    out.extend(line.strip() for line in f if line.strip())
            except OSError as e:
                raise OSError("读不了训练集 %s：%s" % (t, e)) from e
        else:
            out.extend(r.get("q") or r.get("text") or "" for r in recs)
    return out


FULLWIDTH = str.maketrans({"．": ".", "，": ",", "－": "-", "＋": "+", "：": ":"})


def _norm(s):
    """比对用的文本：去空白，全角标点先折成半角。

    不折全角的话「答案：（－18）」里的负号没法和 gold 的 "-18" 对上——
    之前就是这样把一条对的答案判成错的。
    """
    if s is None:
        return ""
    s = str(s).translate(FULLWIDTH).strip()
    s = re.sub(r"\s+", "", s)
    return s


_NUM_PAT = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _num(s):
    """把答案文本解析成数：去千分位、空格、货币符号与常见量词，容忍全角与科学计数法。

    解析不了就返回 None（文字答案）。这一步是"12.0 与 12 算同一个答案"的基础。
    """
    if s is None:
        return None
    t = str(s).translate(FULLWIDTH).strip()
    t = t.replace(",", "").replace(" ", "")
    t = t.strip("￥¥$元个只")
    if not re.fullmatch(_NUM_PAT, t):
        return None
    return float(t)


_FRAC_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)")


def _fraction(s):
    """答案写成 a/b 时给出它的值；不是分数就 None。

    gold 写 "1/2" 时，末数法会把最后一个数读成 2 —— 这是错的，先在这儿换掉。
    """
    if s is None:
        return None
    t = str(s).translate(FULLWIDTH).strip().replace(",", "").replace(" ", "")
    m = _FRAC_RE.fullmatch(t)
    if not m:
        return None
    den = float(m.group(2))
    if den == 0:
        return None
    return float(m.group(1)) / den


def _value(s):
    """数值答案：分数优先，其次普通数。两种都解析不了返回 None。"""
    v = _fraction(s)
    return v if v is not None else _num(s)


def _gold_value(g):
    """gold 的数值。老行为兜底：gold 不是纯数时取它最后一个数（"46元"、"第46题"）。"""
    v = _value(g)
    if v is not None:
        return v
    tail = extract_last_number(g)
    return _value(tail) if tail is not None else None


def _answer_eq(x, y, gold):
    """分数 gold 允许三位小数级别的舍入（1/3 与 0.333）；普通数照旧严格。"""
    rel = 2e-3 if _fraction(gold) is not None else 1e-9
    return _num_eq(x, y, rel)


def _num_eq(x, y, rel=1e-9):
    """两个数是不是同一个答案。

    整数必须精确相等：相对误差在 1e11 这种量级上会放大到 ±126，
    "126657980369" 和 "126657980379" 就被当成同一个数了。
    """
    fx, fy = float(x), float(y)
    if fx.is_integer() and fy.is_integer():
        return fx == fy
    return abs(fx - fy) <= rel * max(1.0, abs(fx), abs(fy))


def _num_in(gold, text):
    """数字答案出现在文本里：前后不能是数字或小数点，否则「12」会命中「120」。"""
    return re.search(r"(?<![\d.])" + re.escape(gold) + r"(?![\d.])", text) is not None


_PCT_RE = re.compile(r"^([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)%$")


def _pct_value(s):
    """纯百分数文本 → 数值（"35%" → 0.35）；不是百分数返回 None。"""
    if s is None:
        return None
    t = str(s).translate(FULLWIDTH).strip().replace(",", "").replace(" ", "")
    m = _PCT_RE.fullmatch(t)
    return float(m.group(1)) / 100.0 if m else None


def _same_answer(gold, got):
    """两边是不是同一个答案：数值优先，百分数与小数互认（35% 与 0.35 同一个数）。

    互认只在"一边带 %、另一边不带"时触发，而且两种折算都试：
    35% 既认 0.35（折成小数），也认 35（把 35 当百分数写法）。
    """
    gv, cv = _value(gold), _value(got)
    gp, cp = _pct_value(gold), _pct_value(got)
    if (gv is not None or gp is not None) and (cv is not None or cp is not None):
        if gp is not None and cv is not None:
            return (_answer_eq(gp, cv, gold) or _answer_eq(gp * 100, cv, gold))
        if cp is not None and gv is not None:
            return (_answer_eq(gv, cp, gold) or _answer_eq(gv, cp * 100, gold))
        a = gv if gv is not None else gp
        b = cv if cv is not None else cp
        return _answer_eq(a, b, gold)
    return None


# ---------------------------------------------------------------- 判分
def _scan_text(t):
    """取数之前先归一的文本：全角符号（－18 要算负数）、千分位逗号（1,200 不是 1 和 200）。

    只把"两边都是数字的逗号"删掉，句子里的逗号不动。
    """
    s = str(t or "").translate(FULLWIDTH)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)


def extract_last_number(text):
    if not text:
        return None
    m = NUM_RE.findall(_scan_text(text))
    return m[-1] if m else None


def extract_answer_line(text):
    """取最后一个「答案：xxx」里的内容；没有就返回 None。"""
    if not text:
        return None
    hits = ANSWER_LINE_RE.findall(str(text))
    if not hits:
        return None
    return _TAIL_PUNCT_RE.sub("", hits[-1].strip())


def _content_match(gold, got):
    """取到的内容和 gold 是不是同一个答案：数字走数值/边界匹配，文字走归一化包含。"""
    same = _same_answer(gold, got)
    if same is not None:
        return same
    g = _norm(gold)
    cand = _norm(got)
    if not g or not cand:
        return False
    if cand == g:
        return True
    # 文字答案允许答案行里包含 gold（如「答案是 Co」）；
    # 数字答案走边界匹配，避免「12」被「120」命中
    if _gold_value(gold) is not None:
        return _num_in(g, cand)
    return g in cand


def score_answer_line(rec):
    got = extract_answer_line(rec.get("out") or rec.get("pred"))
    if got is None:
        return False
    return _content_match(rec.get("gold"), got)


# ---- 两档提取（2026-11-26）------------------------------------------------
# 严格：只认规范的「答案：」行。
# 宽松：认不到时取最后一行、剥掉提示前缀（「答案是」「答：」「所以」…）再比内容。
# 宽松不是"全文里出现过 gold 就算对"——那是上限口径，只能报量级，不能当判据。
_LAST_LINE_STRIP_RE = re.compile(
    r"^\s*(?:最终答案|正确答案|答案|答|所以|因此|于是|综上|总之|那么|最后)"
    r"\s*(?:是|为|就是|等于)?\s*[:：]?\s*")


def _strip_last_line_prefix(line):
    """末行可能连着几层前缀（「所以答案是 853」），一层层剥，最多三趟。"""
    s = line
    for _ in range(3):
        t = _LAST_LINE_STRIP_RE.sub("", s).strip()
        if not t or t == s:
            break
        s = t
    return s


def extract_answer_tiered(text):
    """返回 (内容, 档位)。档位：answer_line = 规范答案行 / last_line = 末行剥前缀 / none。"""
    s = str(text or "")
    got = extract_answer_line(s)
    if got is not None and _norm(got):
        return got, "answer_line"
    lines = [l.strip() for l in s.strip().splitlines() if l.strip()]
    if not lines:
        return None, "none"
    cand = _TAIL_PUNCT_RE.sub("", _strip_last_line_prefix(lines[-1])).strip()
    if not _norm(cand):
        return None, "none"
    return cand, "last_line"


def _gold_for_tier(gold):
    """知识题集的 gold 自带「答案：」前缀（gold="答案：Co"）。两档比内容前先剥掉，
    否则取出来的 "Co" 跟 "答案：Co" 永远对不上。

    只改两档口径，不动 score_answer_line —— 已投稿的 976 判分分布按旧行为算的。
    """
    g = str(gold or "")
    inner = extract_answer_line(g)
    if inner is not None and _norm(inner) and _norm(inner) != _norm(g):
        return inner
    return g


def score_answer_tiered(rec):
    """两档判分：strict 只认「答案：」行，loose 再退到末行剥前缀。

    返回 {"strict", "loose", "tier"}。差的那部分就是"答案写对了、但机器没按位置读到"。
    """
    got, tier = extract_answer_tiered(rec.get("out") or rec.get("pred"))
    if got is None:
        return {"strict": False, "loose": False, "tier": "none"}
    ok = bool(_content_match(_gold_for_tier(rec.get("gold")), got))
    return {"strict": ok and tier == "answer_line", "loose": ok, "tier": tier}


# 宽松口径用的关键词：「答案是 X」「答：X」都认，冒号可省
_LOOSE_KW_RE = re.compile(r"(?:答案|答)\s*(?:是)?\s*[:：]?\s*")


def extract_answer_loose(text):
    """宽松取答案：认得「答案是 X」「答：X」，取关键词后面第一个数（LaTeX 外壳不影响）。

    只当**诊断**用，不当判据：判分器一般没有这么松，所以它算出来的分不能拿去替换答案行口径。
    它回答的是另一个问题——"答案其实在文本里，只是字面写法不对，机器读不到吗"。
    """
    s = str(text or "")
    hits = list(_LOOSE_KW_RE.finditer(s))
    if not hits:
        return None
    tail = s[hits[-1].end():]
    m = NUM_RE.search(_scan_text(tail))
    return m.group(0) if m else None


def score_answer_line_loose(rec):
    """宽松答案行口径，只在数字题上有意义；返回 None 表示不适用。"""
    gold = rec.get("gold")
    g_val = _gold_value(gold)
    if g_val is None:
        return None
    got = extract_answer_loose(rec.get("out") or rec.get("pred"))
    c_val = _value(got) if got is not None else None
    if c_val is None:
        return None
    return _answer_eq(g_val, c_val, gold)


def score_last_number(rec):
    got = extract_last_number(rec.get("out") or rec.get("pred"))
    gold = rec.get("gold")
    g_val = _gold_value(gold)
    if got is None or g_val is None:
        return None  # 不是数字题，这把尺子不适用
    c_val = _value(got)
    if c_val is not None:
        return _answer_eq(g_val, c_val, gold)
    return _norm(got) == _norm(gold)


# ---------------------------------------------------------------- 可插拔抽取器
# 判分口径不是唯一的：中文流水线写「答案：」，英文流水线写 \boxed{} 或 ####。
# 工具不替人选口径，只把几支并报，让人看见差多少。
_BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^{}]*?)\s*\}")


def extract_boxed(text):
    """取最后一个 \\boxed{...} 里的内容；没有就返回 None。容忍 \\boxed {6} 这种空格写法。"""
    if not text:
        return None
    hits = _BOXED_RE.findall(str(text))
    return hits[-1].strip() if hits else None


def extract_after_hash(text):
    """取最后一个 #### 之后的第一个数（GSM8K 参考答案与部分模板的写法）。"""
    s = str(text or "")
    idx = s.rfind("####")
    if idx < 0:
        return None
    m = NUM_RE.search(_scan_text(s[idx + 4:]))
    return m.group(0) if m else None


def _score_with(got, gold):
    if got is None:
        return None
    g_val = _gold_value(gold)
    if g_val is None:
        return _same_answer(gold, got)
    c_val = _value(got)
    if c_val is not None:
        return _answer_eq(g_val, c_val, gold)
    return _norm(got) == _norm(gold)


def score_boxed(rec):
    return _score_with(extract_boxed(rec.get("out") or rec.get("pred")), rec.get("gold"))


def score_after_hash(rec):
    return _score_with(extract_after_hash(rec.get("out") or rec.get("pred")), rec.get("gold"))


EXTRACTORS = {}  # 在 score_last_sentence 定义之后再填，见文件下方


def extract_last_sentence_number(text):
    """按中文标点切末句，再取末数：第三支口径，与"全文末数"只在末句之外有数时才会不同。"""
    s = str(text or "").strip()
    if not s:
        return None
    parts = [p for p in re.split(r"[。！？\n]", s) if p.strip()]
    return extract_last_number(parts[-1]) if parts else None


# 竖式/代码块的形状：围栏、分隔线、或者整行只有数字
_FENCE_RE = re.compile(r"^\s*```", re.MULTILINE)
_RULE_RE = re.compile(r"-{4,}|━{3,}|={4,}")


def is_vertical_text(text):
    """这段输出有没有竖式/代码块的样子（围栏、加减号分隔线、整行数字）。"""
    t = str(text or "")
    if not t:
        return False
    if _FENCE_RE.search(t):
        return True
    if _RULE_RE.search(t) and re.search(r"(?m)^\s*\d[\d\s]*$", t):
        return True
    return False


def _last_line(text):
    lines = [l for l in str(text or "").splitlines() if l.strip()]
    return lines[-1] if lines else ""


def misgrade_stats(records):
    """疑似判分器漏读：明明标成错，但全文末数就是对的，而且末行取不到数。

    重现的是这一类：模型把算式写成竖式/代码块，最后一行是代码围栏，
    评测脚本若按"输出最后一行"取数就取不到，明明算对的题被记成错。
    只在**有 ok 标注**、**全文末数对**、**末行没有数**、**整段是竖式形状**四条同时成立时计入。
    """
    hits = []
    for i, r in enumerate(records):
        if r.get("ok") is None or r.get("ok"):
            continue
        out = r.get("out") or r.get("pred")
        if score_last_number(r) is not True:
            continue
        if extract_last_number(_last_line(out)) is not None:
            continue                        # 末行有数，取数没被卡住
        if not is_vertical_text(out):
            continue
        hits.append({"index": i, "gold": r.get("gold")})
    n = len(records) or 1
    return {"n": len(hits), "rate": len(hits) / n * 100, "examples": hits[:5]}



def score_last_sentence(rec):
    got = extract_last_sentence_number(rec.get("out") or rec.get("pred"))
    gold = rec.get("gold")
    g_val = _gold_value(gold)
    if got is None or g_val is None:
        return None
    c_val = _value(got)
    if c_val is not None:
        return _answer_eq(g_val, c_val, gold)
    return _norm(got) == _norm(gold)


EXTRACTORS.update({
    "answer_line": score_answer_line,
    "last_number": score_last_number,
    "last_sentence": score_last_sentence,
    "boxed": score_boxed,
    "after_hash": score_after_hash,
})


def check_scoring(records, extractor="answer_line"):
    """两支抽取器并排：差多少点、逐条翻转多少。

    注意：如果这批输出**根本没写答案行**，两支尺子的差就不是"格式税"，而是"格式不存在"——
    这时判分对比不适用，只报末数口径。
    """
    n_rec = len(records)
    al = ln = ls = 0
    applicable = 0
    a_on_num = 0
    flips = []
    has_answer_line = 0
    nearmiss = 0                # 「答案是：」「答：」——按没有答案行算，但要能数出来
    loose_ok = 0                # 宽松口径（认「答案是」）判对的数字题条数
    rescue = 0                  # 严格口径漏掉、宽松口径能读出来的条数
    for i, r in enumerate(records):
        txt = r.get("out") or r.get("pred")
        if extract_answer_line(txt) is not None:
            has_answer_line += 1
        elif NEAR_ANSWER_RE.search(str(txt or "")):
            nearmiss += 1
        a = bool(score_answer_line(r))
        al += int(a)
        nnum = score_last_number(r)
        if nnum is None:
            continue
        snum = bool(score_last_sentence(r))
        applicable += 1
        ln += int(bool(nnum))
        ls += int(snum)
        a_on_num += int(a)
        lo = score_answer_line_loose(r)
        if lo is not None:
            loose_ok += int(bool(lo))
            if lo and not a:
                rescue += 1
        # 三支尺子只要不全都一致，这一条就算被读成两种结论。
        # 只比答案行 vs 末数会漏掉"末句"那支的翻转，出现"差 3 点却翻转 0 条"的自相矛盾。
        if len({a, bool(nnum), snum}) > 1:
            flips.append({"index": i, "answer_line": a, "last_number": bool(nnum),
                          "last_sentence": snum,
                          "gold": r.get("gold"), "pred": (r.get("out") or r.get("pred"))})
    coverage = (has_answer_line / n_rec * 100) if n_rec else 0.0
    usable = coverage >= 50.0          # 有没有答案行格式，决定口径对比能不能做

    # 两档提取（2026-11-26）：严格只认「答案：」行，宽松认不到时取末行剥前缀。
    # 只报不投票——已投稿的 976 分布按旧口径出的，不动它。
    tier_counts = Counter()
    tier_strict = tier_loose = 0
    tier_rescue_idx = []
    for i, r in enumerate(records):
        t = score_answer_tiered(r)
        tier_counts[t["tier"]] += 1
        tier_strict += int(t["strict"])
        tier_loose += int(t["loose"])
        if t["loose"] and not t["strict"]:
            tier_rescue_idx.append(i)
    acc_tier_strict = (tier_strict / n_rec * 100) if n_rec else 0.0
    acc_tier_loose = (tier_loose / n_rec * 100) if n_rec else 0.0
    # 题面本身要不要求写答案行：只算"答案："或"最后一行"这种明确的格式要求，
    # 光是出现"答案"两个字不算（很多题面随口一提）
    q_asks = sum(
        1 for r in records
        if ("答案：" in str(r.get("q") or "")) or ("最后一行" in str(r.get("q") or "")))
    q_asks_rate = (q_asks / n_rec) if n_rec else 0.0

    acc_al_all = (al / n_rec * 100) if n_rec else 0.0
    acc_al_num = (a_on_num / applicable * 100) if applicable else 0.0
    acc_loose = (loose_ok / applicable * 100) if applicable else 0.0
    acc_ln = (ln / applicable * 100) if applicable else 0.0
    acc_ls = (ls / applicable * 100) if applicable else 0.0

    # 诊断口径：\boxed{} 与 ####，始终并报，不进投票（默认判定与 976 份的旧数都不受影响）
    def _acc_of(fn):
        hit = ok = 0
        for r in records:
            if _gold_value(r.get("gold")) is None:
                continue
            res = fn(r)
            if res is None:
                continue
            hit += 1
            ok += int(bool(res))
        return ((ok / hit * 100) if hit else 0.0), hit

    acc_boxed, n_boxed = _acc_of(score_boxed)
    acc_hash, n_hash = _acc_of(score_after_hash)

    primary, primary_name = acc_al_num, "答案行"
    if extractor != "answer_line":
        p_acc, p_n = _acc_of(EXTRACTORS[extractor])
        primary, primary_name = p_acc, extractor
        coverage = (p_n / n_rec * 100) if n_rec else 0.0
        usable = coverage >= 50.0
        applicable = p_n

    gap = None
    if usable and applicable:
        # 三支尺子必须在同一批题上比：答案行也用数字题子集作分母。
        # 否则混入文字题时，"分母不同"会被算成"判分差异"，直接假 bad。
        gap = max(primary, acc_ln, acc_ls) - min(primary, acc_ln, acc_ls)

    return {
        "n": n_rec,
        "n_numeric": applicable,        # 数字题条数；口径对比的分母
        "answer_line_coverage": coverage,
        "answer_line_nearmiss": nearmiss,
        "answer_line_nearmiss_rate": (nearmiss / n_rec * 100) if n_rec else 0.0,
        "q_asks_answer_line": q_asks_rate,
        "applicable": usable,
        "acc_answer_line": acc_al_all,          # 全题分母，展示用
        "acc_answer_line_numeric": acc_al_num,  # 数字题子集，与另两支同分母
        "acc_answer_line_loose": acc_loose,     # 宽松口径（诊断用，不投票）
        "loose_rescue": rescue,                 # 严格漏掉、宽松能读出来的条数
        "acc_tier_strict": acc_tier_strict,     # 两档：严格（只认「答案：」行），全题分母
        "acc_tier_loose": acc_tier_loose,       # 两档：宽松（末行剥前缀），全题分母
        "tier_rescue": len(tier_rescue_idx),    # 严格读不到、宽松读到的条数
        "tier_counts": {k: tier_counts.get(k, 0)
                        for k in ("answer_line", "last_line", "none")},
        "acc_last_number": acc_ln,
        "acc_last_sentence": acc_ls,
        "extractor": extractor,
        "acc_boxed": acc_boxed,
        "n_boxed": n_boxed,
        "acc_after_hash": acc_hash,
        "n_after_hash": n_hash,
        "flips": len(flips) if usable else 0,
        "flip_examples": flips[:5] if usable else [],
        "gap_points": gap,                      # 同分母上的三支最大差
        "gap_basis": "numeric_subset",
        "accs": [
            (primary_name, primary),
            ("末数", acc_ln),
            ("末句末数", acc_ls),
        ],
    }


# ---------------------------------------------------------------- 模式
def looks_like_steps(out):
    if not out:
        return False
    text = str(out)
    if ARITH_RE.search(text):
        return True
    if any(w in text for w in STEP_WORDS):
        return True
    # 光有换行不算"写步骤"：两行都带数字（分步/竖式）才算
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return len(lines) >= 2 and sum(1 for l in lines if re.search(r"\d", l)) >= 2


def _mode_skel(out, n=24):
    """句骨：数字归 #、空白去掉、取前 n 字。固定句式（模板）会撞在一起。"""
    s = re.sub(r"\d+(?:\.\d+)?", "#", str(out or ""))
    s = re.sub(r"\s+", "", s)
    return s[:n]


# 题面有没有点名要写步骤/过程：只认明确要求，随口提一句不算（`过程中` 这种也排除）
_ASKS_STEPS_RE = re.compile(r"分步|步骤|一步一步|逐步思考|写过程|写出过程|过程要写")


def check_mode(records):
    n = len(records)
    if not n:
        return {"n": 0}
    step = sum(1 for r in records if looks_like_steps(r.get("out") or r.get("pred")))
    bare = 0
    lens = []
    skels = []
    ar = 0
    ar_nostep = 0
    for r in records:
        out = (r.get("out") or r.get("pred") or "")
        text = str(out).strip()
        lens.append(len(text))
        if not text:
            continue
        skels.append(_mode_skel(text))
        q = str(r.get("q") or "")
        if ("计算" in q) or re.search(r"\d+\s*[+\-×*/]", q):
            ar += 1
            if not looks_like_steps(text):
                ar_nostep += 1
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            bare += 1
    top = 0
    if skels:
        from collections import Counter
        top = Counter(skels).most_common(1)[0][1]
    # 题面有没有要求分步：决定"句式一致"算不算问题（要求了就是照做）
    asks = sum(1 for r in records if _ASKS_STEPS_RE.search(str(r.get("q") or "")))
    return {
        "n": n,
        "step_rate": step / n * 100,
        "bare_rate": bare / n * 100,
        "avg_chars": sum(lens) / n,
        # 模板：固定句式占比；无链：算术题里没写过程的比例
        "tpl_skel_rate": (top / len(skels) * 100) if skels else 0.0,
        "arith_no_step_rate": (ar_nostep / ar * 100) if ar else 0.0,
        "q_asks_steps": asks / n * 100,
    }


# ---------------------------------------------------------------- 污染
_PUNCT_RE = re.compile(r"[\s，。？！、；：,.?!;:\"'“”‘’（）()【】\[\]—－=＝]+")


def _qkey(s):
    """题干规范化：去空白与标点。

    不截断：以前截到 300 字，前缀相同、后半不同的两道长题会撞成"同一道题"，
    这是一条实打实的假阳性。提示语（"请先分步思考，最后一行写：答案：…"）
    在规范化后仍会留在原处，所以"同一道题、不同提示语"要靠前缀关系来抓。
    """
    return _PUNCT_RE.sub("", str(s or ""))


def _train_last_field(t):
    """训练集行若是「题干 + 答案」格式，取最后一个字段当答案。"""
    parts = re.split(r"[\t,，|]", str(t or ""))
    return parts[-1].strip() if len(parts) > 1 else ""


def check_contamination(records, train_texts):
    """两层指纹：题干重合（含「同题换提示语」），以及答案字段重复。"""
    train_keys = set()
    for t in train_texts:
        k = _qkey(t)
        if len(k) >= 4:
            train_keys.add(k)
    hit_q = 0
    for r in records:
        q = _qkey(r.get("q"))
        if len(q) < 4:
            continue
        if q in train_keys:
            hit_q += 1
            continue
        # 同题换提示语：一条是另一条的前缀，且长度不能差太远（防止同开头的不同题）
        if len(q) >= 20 and any(
                (q.startswith(k) or k.startswith(q)) and abs(len(k) - len(q)) < 60
                for k in train_keys):
            hit_q += 1

    golds = [r.get("gold") for r in records if r.get("gold") is not None]
    train_golds = set()
    for t in train_texts:
        last = _train_last_field(t)
        if last:
            n = _num(last)
            train_golds.add(n if n is not None else _norm(last))
    hit_g = 0
    for g in golds:
        gn = _num(g)
        key = gn if gn is not None else _norm(g)
        if key in train_golds:
            hit_g += 1

    # 记录里根本没有 ok 字段时，准确率是"没有"而不是"0%"——别拿 0 去判满分指纹
    has_ok = any("ok" in r for r in records)
    ok = sum(1 for r in records if r.get("ok")) if has_ok else 0
    return {
        "n": len(records),
        "checked": bool(train_texts),
        "train_size": len(train_keys),
        "question_overlap": hit_q,
        "question_overlap_rate": hit_q / len(records) * 100 if records else 0.0,
        "gold_overlap": hit_g,
        "gold_overlap_rate": hit_g / len(golds) * 100 if golds else 0.0,
        "has_ok": has_ok,
        "acc": (ok / len(records) * 100) if (has_ok and records) else None,
        "ceiling_suspect": bool(records) and has_ok and ok == len(records),
    }


# ---------------------------------------------------------------- 抄题面
def copied_line_rate(records):
    """答案行里把题干原样抄回去的比例：合规率满格、准确率却很低时，这一项能定位问题。"""
    hit = 0
    for r in records:
        q = str(r.get("q") or "")
        out = r.get("out") or r.get("pred") or ""
        line = extract_answer_line(out)
        if not line or not q:
            continue
        core = re.sub(r"\s+", "", re.sub(r"[\s?？=＝:：]+$", "", q))
        if len(core) < 4:
            continue
        if core in re.sub(r"\s+", "", line):
            hit += 1
    return hit / len(records) * 100 if records else 0.0


_TRAIL_PUNCT = re.compile(r"[\s。．.；;？?！!]+$")

# 「这串字像不像在讲怎么写答案」：模板占位符说的是写法（跟数字、写一行、填内容），
# 而模型统一拒答（「我无法确定」「题目不完整」）是模型自己的问题，不能算到模板头上。
# 2026-11-24 试出来的反例全在这条线上：那几句一个写法动词都没有。
_INSTR_HINT = re.compile(r"写|填|跟|给|格式|一行|直接|输出|竖式|冒号|题号|编号"
                         r"|fill|write|format", re.I)
# 只给名词的占位符：「最后一行写『答案：内容』」是论文里记过的那套老模板，
# 模型抄回来的就是一个光秃秃的名词，所以名词也得算——但只在没有拒答/指代词时。
_PLACEHOLDER_NOUN = re.compile(r"结果|内容|数值|数字|答案|待填|待定|取值|"
                               r"number|value|result|answer", re.I)
# 指代别处/拒答/摆烂：这类"答案"是模型在推脱，不是模板示例，别算到模板头上。
# 「（见下）」「结果如上」「答案在正文」全落在这条线上。
_NOT_TEMPLATE = re.compile(r"无法|不能|不会|未能|没有|不知道|不清楚|不确定|不完整"
                           r"|抱歉|需要更多|略|如上|如下|见下|见上|同上|正文|见附|详见")
# 单个字母/符号占位符：整条答案行就这么一个东西才算，不按包含匹配。
_BARE_MARKS = ("x", "X", "×", "xx", "xxx", "XX", "-", "—", "…", "......")


def _looks_placeholder(text):
    """这串字像不像模板里的占位符（写法和名词这两种来路都认，推脱的话不认）。"""
    t = _norm(text)
    if len(t) < 1 or re.search(r"\d", t):
        return False                      # 含数字的是正常答案
    if _NOT_TEMPLATE.search(t):
        return False
    if t in _BARE_MARKS:
        return True
    return bool(_INSTR_HINT.search(t) or _PLACEHOLDER_NOUN.search(t))


def _q_placeholder(q):
    """题面里「答案：」后面那串示例文字（「答案：后面直接跟数字」「答案：内容」）。

    模板经常把写法说明写成示例，模型会把示例当答案抄回来。含数字的不算
    （「答案：135」是正常题面），推脱/指代的话也不算。
    """
    hits = list(re.finditer(r"(?:答案|答)\s*[:：]\s*(.+)$", str(q or ""), re.MULTILINE))
    if not hits:
        return ""
    text = _TRAIL_PUNCT.sub("", hits[-1].group(1).strip())
    return text if _looks_placeholder(text) else ""


def placeholder_stats(records):
    """模板占位符被抄进答案行了吗——两种来路都抓，因为模板不一定在 q 里。

    1) 题面自带示例：q 里有「答案：后面直接跟数字」，答案行也是这句；
    2) 模板在 system / 提示语里，题干看不到：答案行是**同一串占位符反复出现**。
       这一条要排除「答案本来就重复」的题集（重复串得和 gold 不一样才算）。
    """
    from_q = 0
    q_text = ""
    for r in records:
        ph = _q_placeholder(r.get("q"))
        line = extract_answer_line(r.get("out") or r.get("pred"))
        if not (ph and line and _norm(ph) in _norm(line)):
            continue
        if _norm(line) == _norm(r.get("gold")):
            continue                      # 示例正好就是正确答案，不算抄模板
        from_q += 1
        if not q_text:
            q_text = ph

    lines = []
    for r in records:
        line = extract_answer_line(r.get("out") or r.get("pred"))
        if not line:
            continue
        nl = _norm(line)
        if re.fullmatch(r"[-+]?[\d.,]+", nl):
            continue
        if nl == _norm(r.get("gold")):
            continue                    # 答案本来就长这样，不是抄模板
        if not _looks_placeholder(nl):
            continue                    # 拒答/指代/普通答错，不是模板示例
        lines.append(nl)
    const_text, const_n = ("", 0)
    suspect_text, suspect_n = ("", 0)
    if lines:
        text, n = Counter(lines).most_common(1)[0]
        if n >= 3 and n / len(records) >= 0.10:
            const_text, const_n = text, n
        else:
            # 三五个样本算百分比没意义，但也不能装作没看见——报出来，不判档。
            # 单独一条出现在大文件里多半是偶发噪声，只有够两条或占比够高才值得提。
            if n >= 2 or (n / len(records) >= 0.20):
                suspect_text, suspect_n = text, n

    n_rec = len(records) or 1
    ref_text = q_text if from_q >= const_n else const_text
    # 合计口径：答案行里**带着**这串占位符的条数（含后面补了数字的「占位符+答案」）。
    # 这一档不进判定——答案写出来了，判分读得到——但它才是论文 §3.2 里那个 49.2%，
    # 也是"格式被污染了多少"的实数。976 份 13 个文件里有 50 条这种。
    echo_n = 0
    if ref_text:
        # 去掉尾巴的句号再比：模板是「后面直接跟数字。」，模型抄成「后面直接跟数字是1219。」
        key = _norm(_TRAIL_PUNCT.sub("", ref_text))
        for r in records:
            line = extract_answer_line(r.get("out") or r.get("pred"))
            if len(key) < 2 or not line:
                continue
            if key in _norm(line) and _norm(line) != _norm(r.get("gold")):
                echo_n += 1
    if from_q >= const_n:
        return {"source": "q" if from_q else "none", "text": q_text, "count": from_q,
                "rate": from_q / n_rec * 100,
                "echo_count": echo_n, "echo_rate": echo_n / n_rec * 100,
                "suspect_text": suspect_text, "suspect_count": suspect_n}
    return {"source": "constant" if const_n else "none", "text": const_text,
            "count": const_n, "rate": const_n / n_rec * 100,
            "echo_count": echo_n, "echo_rate": echo_n / n_rec * 100,
            "suspect_text": suspect_text, "suspect_count": suspect_n}


# ---------------------------------------------------------------- 汇总
# 阈值是策略不是真理：改它们不会让判定更"对"，只会换一批文件进不同档。
# 全语料上的敏感性见 README「阈值」，所以这里做成可改的，别藏在代码里。
DEFAULT_THR = {"gap_bad": 10.0, "gap_warn": 3.0, "broken": 10.0, "miss": 30.0,
               "gap_auto": False,
               # 模板占位符：≥30% 判 bad（这批数不能当证据），≥10% 判 warn；
               # 少于 tpl_min 条不判档——三五个样本算百分比没意义（3 条里 2 条就是 67%）。
               "tpl_bad": 30.0, "tpl_warn": 10.0, "tpl_min": 5}


def noise_gap_threshold(n_numeric, floor=5.0):
    """猜想的判分线：两支口径差的"显著性线" = 2×1.96×SE，最坏情况 p=0.5 时等于 98/√n 点。

    n=120 → 8.9 点，正好落在实测的平台（8 与 10 之间没有文件）上；
    固定 10 点相当于只对"一百来道题"的文件说过头话，n=20 的小样本会被它误判。
    floor 是"实践上不值得为它改结论"的下限：大文件上 3 点的差统计显著，但没有意义。
    """
    import math
    return max(floor, 98.0 / math.sqrt(max(int(n_numeric), 1)))


def verdicts(scoring, mode, contam, fid=None, thr=None):
    """把数字翻成档位：ok / warn / bad；模式那项只到 info（不参与总判定）。"""
    t = dict(DEFAULT_THR)
    t.update(thr or {})
    if t.get("gap_auto"):
        t["gap_bad"] = noise_gap_threshold(scoring.get("n_numeric") or 0)
    v = {}
    if not scoring.get("applicable", True):
        cov = scoring.get("answer_line_coverage", 0.0)
        asks = scoring.get("q_asks_answer_line", 0.0)
        if asks >= 0.5:
            v["scoring"] = "warn"
            v["scoring_note"] = ("题面要求了答案行（%.0f%% 的题面提到），但输出只有 %.0f%% 带——"
                                 "模型没遵守；此时只报末数口径（%.1f%%）"
                                 % (asks * 100, cov, scoring.get("acc_last_number", 0)))
        else:
            v["scoring"] = "info"
            v["scoring_note"] = ("题面只有 %.0f%% 提到答案行——模板本身没要求，输出没有答案行不是模型的问题；"
                                 "判分口径对比不适用，只报末数口径（%.1f%%）"
                                 % (asks * 100, scoring.get("acc_last_number", 0)))
    else:
        gap = abs(scoring.get("gap_points") or 0.0)
        cov = scoring.get("answer_line_coverage", 0.0)
        acc = scoring.get("acc_answer_line", 0.0)
        copied = scoring.get("copied_line_rate", 0.0)
        if copied >= 50:
            v["scoring"] = "bad"
            v["scoring_note"] = ("答案行覆盖率 %.0f%%，其中 %.0f%% 的答案行把题干抄了回去"
                                 "——格式全合规，内容没算" % (cov, copied))
        elif copied > 0:
            v["scoring"] = "warn"
            v["scoring_note"] = "%.0f%% 的答案行里含题干原文，疑似抄题面" % copied
        elif gap >= t["gap_bad"]:
            v["scoring"] = "bad"
            v["scoring_note"] = ("三支尺子差 %.1f 点（线 %.0f），同一批输出被读成两种结论"
                                 % (gap, t["gap_bad"]))
        elif gap >= t["gap_warn"] or scoring.get("flips", 0):
            v["scoring"] = "warn"
            v["scoring_note"] = "三支尺子差 %.1f 点，逐条翻转 %d 条" % (gap, scoring.get("flips", 0))
        else:
            v["scoring"] = "ok"
            v["scoring_note"] = ""

    # 模板占位符被抄回：这是模板的锅，不是"模型判分不一致"。
    # 单列成第 5 项：≥30% 判 bad（这批数不能当证据）、≥10% 判 warn、少于 tpl_min 条只看不改档；
    # 判分那支降成 na——答案行尺子量的是模板写的示例，不是模型的答案，硬算出来的差是假差。
    ph = scoring.get("placeholder") or {}
    ph_n = ph.get("count", 0)
    ph_rate = ph.get("rate", 0.0)
    if ph_n >= t["tpl_min"] and ph_rate >= t["tpl_bad"]:
        v["tpl"] = "bad"
    elif ph_n >= t["tpl_min"] and ph_rate >= t["tpl_warn"]:
        v["tpl"] = "warn"
    else:
        v["tpl"] = "info" if ph_n else "ok"
    if v["tpl"] in ("bad", "warn"):
        shown = ("「%s」" % ph["text"][:16]) if ph.get("text") else ""
        gap0 = scoring.get("gap_points")
        was = v["scoring"]
        echo_n, echo_r = ph.get("echo_count", ph_n), ph.get("echo_rate", ph_rate)
        v["tpl_note"] = ("模板占位符泄漏 %d 条（%.0f%%）：题面/提示语把写法说明当成了示例，"
                         "模型照抄回去，这批输出的格式分是假的" % (ph_n, ph_rate))
        if echo_n > ph_n:
            v["tpl_note"] += ("；另有 %d 条占位符后面补了数字（合计 %d 条，%.1f%%）"
                              "——这类答案还在，没算进档" % (echo_n - ph_n, echo_n, echo_r))
        v["owner_tpl"] = "template"
        if v["tpl"] == "bad":
            v["scoring_unpolluted"] = was          # 原来的判分档留在 JSON 里，别丢信号
            v["scoring"] = "na"
            v["scoring_note"] = (
                "答案行口径不可比：%d 条（%.0f%%）答案行抄的是模板里的占位符%s%s"
                "——尺子量的是模板写的示例，不是模型的答案；先改模板再谈模型"
                % (ph_n, ph_rate, shown,
                   ("（未污染时判 %s，三支尺子差 %s 点）"
                    % (was, "n/a" if gap0 is None else "%.1f" % gap0)) if was != "na" else ""))
    else:
        sus_n = ph.get("suspect_count", 0)
        if ph_n:
            v["tpl_note"] = ("%d 条答案行像模板占位符（%.0f%%），条数不到 %d，只看不改档"
                             % (ph_n, ph_rate, t["tpl_min"]))
        elif sus_n:
            v["tpl"] = "info"
            v["tpl_note"] = ("另有 %d 条答案行像模板占位符（「%s」），样本太少不判档"
                             % (sus_n, (ph.get("suspect_text") or "")[:16]))
        else:
            v["tpl_note"] = ""
        v["owner_tpl"] = "-"

    # na 不等于"平"：口径对比不适用时，如果差其实算得出来，就把差单独留一个字段。
    # 2026-11-26 标定时发现的漏报：两条被判 na 的文件实际差 45.0 / 56.7 点，
    # 读者只看到 na，不知道这两支尺子分歧很大。
    gap_na = scoring.get("gap_points")
    if v["scoring"] == "na" and gap_na is not None:
        v["scoring_gap_within_na"] = round(float(gap_na), 1)

    # 只是字面写法不对（「答案是 X」）：判分器读不到，但答案确实写了
    resc = scoring.get("loose_rescue", 0)
    nnum = scoring.get("n_numeric") or 0
    if resc >= 3 and nnum and resc / nnum >= 0.10:
        old = v.get("scoring_note") or ""
        v["scoring_note"] = (old + ("；" if old else "")
                             + "另 %d 条写成「答案是」，严格口径读不到"
                               "（宽松 %.1f%% → %.1f%%）"
                             % (resc, scoring.get("acc_answer_line_numeric", 0.0),
                                scoring.get("acc_answer_line_loose", 0.0)))

    # 判分器漏读：标成错、全文末数却对、末行取不到数——竖式/代码块那一类
    mg = scoring.get("misgrade") or {}
    if mg.get("rate", 0.0) >= 10.0:
        old = v.get("scoring_note") or ""
        v["scoring_note"] = (old + ("；" if old else "")
                             + "%d 条（%.0f%%）被判错但全文末数对，末行取不到数"
                               "（竖式/代码块）——判分器按末行取数会漏读"
                             % (mg["n"], mg["rate"]))

    step = mode.get("step_rate", 0.0)
    tpl_skel = mode.get("tpl_skel_rate", 0.0)
    nostep = mode.get("arith_no_step_rate", 0.0)
    asks_steps = mode.get("q_asks_steps", 0.0)
    # 只看无链：算术题里大面积没写过程 = 模板灌出来的写法。
    # 固定句式默认不判（题面要求分步、6 条照做也会撞句式，那是照做不是模板）。
    # 阈值 60/90，100 份人工标注上 0 假阳性。
    if nostep >= 90:
        v["mode"] = "bad"
        v["mode_note"] = ("无链硬伤：算术题里 %.0f%% 的输出没写过程 —— "
                          "这批输出是同一个模板灌出来的，分数不能当能力证据" % nostep)
    elif nostep >= 60:
        v["mode"] = "warn"
        v["mode_note"] = ("无链提醒：算术题里 %.0f%% 的输出没写过程（固定句式占 %.0f%%）—— "
                          "先确认题面有没有要求过程，没要求就记成写法问题" % (nostep, tpl_skel))
    elif asks_steps < 50 and tpl_skel >= 80:
        # 2026-11-26：题面没点名要写步骤，输出却有八成以上撞同一个句骨 = 训练数据灌出来的句式。
        # 题面要求过的那些（asks_steps ≥ 50）不判——照做也会撞句式，那是照做。
        # 100 份人工标注：这一条把写法的召回从 0.61 抬到 0.79，精确率仍是 1.00。
        v["mode"] = "warn"
        v["mode_note"] = ("句式模板：题面没要求分步（%.0f%% 提到），但 %.0f%% 的输出是同一个句骨——"
                          "写法来自训练数据，不是题面" % (asks_steps, tpl_skel))
    elif step >= 95 or step <= 5:
        v["mode"] = "info"
        v["mode_note"] = "模式率极端（%.0f%%）：同一任务换 system 或权重时，先固定它再比分数" % step
    else:
        v["mode"] = "ok"
        v["mode_note"] = ""

    # 污染：只有"确实查到重合"才算硬伤；满分只是提醒（很多域本来就该封顶）
    # 没给训练集时不能报 ok——那是"没比过"，不是"比完没重合"。满分指纹不依赖训练集，照旧判。
    checked = bool(contam.get("checked", False))
    if contam.get("question_overlap", 0):
        v["contam"] = "bad"
        v["contam_note"] = "题干与训练集重合 %d 条 —— 这批分数不能当能力证据" % contam["question_overlap"]
    elif checked and contam.get("gold_overlap_rate", 0) >= 30:
        v["contam"] = "warn"
        v["contam_note"] = ("答案与训练集重合 %.0f%% —— 题干没重合但答案重复，"
                            "先确认是不是同一批事实换了问法" % contam["gold_overlap_rate"])
    elif contam.get("ceiling_suspect"):
        v["contam"] = "warn"
        v["contam_note"] = ("准确率 100%：若这个域本来就能封顶，满分本身就是污染的指纹；"
                            "先确认题集与训练集有没有重合")
    elif not checked:
        v["contam"] = "info"
        v["contam_note"] = ("没给训练集（--train），题干/答案重合这一项**没有查**；"
                            "这里报的是未检查，不是未发现重合")
    else:
        v["contam"] = "ok"
        v["contam_note"] = ""

    # 保真：只在"写不写算式"有得看的域内投票；域外报 na，投 warn 不投 bad
    f = fid or {}
    fn = f.get("n") or 0
    if not fn:
        v["fid"] = "na"
        v["fid_note"] = "没有记录，无从判断"
    elif not f.get("domain_ok", True):
        v["fid"] = "na"
        v["fid_note"] = f.get("domain_note") or "竖式/逐位写法过多，不在本尺子的适用域"
    elif f.get("none_rate", 100.0) >= 90.0:
        v["fid"] = "na"
        v["fid_note"] = ("%.0f%% 的输出只给一个数，没有算式可查——这一项不适用"
                         % f.get("none_rate", 0.0))
    else:
        broken_rate = f.get("broken", 0) / fn * 100
        miss_rate = f.get("miss", 0) / fn * 100
        if broken_rate >= t["broken"] or miss_rate >= t["miss"]:
            v["fid"] = "warn"
            v["fid_note"] = ("失保 %.0f%% / 漏项 %.0f%%（线 %.0f / %.0f）：链本身有问题，"
                             "这些数不能当过程分的证据"
                             % (broken_rate, miss_rate, t["broken"], t["miss"]))
        else:
            v["fid"] = "ok"
            v["fid_note"] = ""

    # 责任归属：改哪儿才管用。占位符泄漏已经是独立一项（tpl）的责任，判分那格不再重复认领。
    if v["tpl"] in ("bad", "warn"):
        v["owner_scoring"] = "-"
    elif not scoring.get("applicable", True):
        v["owner_scoring"] = "template" if scoring.get("q_asks_answer_line", 0) < 0.5 else "model"
    elif scoring.get("copied_line_rate", 0) > 0:
        v["owner_scoring"] = "model"
    elif v["scoring"] in ("bad", "warn"):
        v["owner_scoring"] = "rubric"
    else:
        v["owner_scoring"] = "-"
    v["owner_mode"] = "design" if v["mode"] == "info" else "-"
    v["owner_contam"] = "data" if v["contam"] in ("bad", "warn") else "-"
    v["owner_fid"] = "model" if v["fid"] in ("warn", "bad") else "-"

    # info / na 不参与总判定；mode（模板/无链）单列报、不改总判定——
    # 第一篇文章的 976 分布按旧口径出，这一项 11-26 新加，只服务第二篇的标注对账
    codes = [v[k] for k in ("scoring", "tpl", "contam", "fid")]
    v["worst"] = "bad" if "bad" in codes else ("warn" if "warn" in codes else "ok")
    return v


def report(records, train_texts=None, path="", thr=None, extractor="answer_line"):
    from .fidelity import fidelity_stats

    scoring = check_scoring(records, extractor=extractor)
    scoring["copied_line_rate"] = copied_line_rate(records)
    scoring["placeholder"] = placeholder_stats(records)
    scoring["misgrade"] = misgrade_stats(records)
    mode = check_mode(records)
    contam = check_contamination(records, train_texts or [])
    fid = fidelity_stats(records)
    v = verdicts(scoring, mode, contam, fid, thr)
    tc = scoring.get("tier_counts") or {}
    if tc.get("last_line") and tc.get("answer_line"):
        v["tier"] = "mixed"            # 一部分答案只有末行读得到
    elif tc.get("last_line"):
        v["tier"] = "last_line"
    else:
        v["tier"] = "answer_line"
    t = dict(DEFAULT_THR)
    t.update(thr or {})
    return {"path": path, "scoring": scoring, "mode": mode, "contam": contam,
            "fid": fid, "verdict": v, "thresholds": t}
