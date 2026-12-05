import json
import re
import unicodedata
from pathlib import Path


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class QwenTokenizer:
    BOS = 151646
    EOS = 151643
    USER = 151644
    ASSISTANT = 151645
    EOT = 151647
    THINK_START = 151648
    THINK_END = 151649
    NL = 198

    def __init__(self, vocab_path: Path):
        data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.tokens = data["tokens"]
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.bpe_ranks = {}
        for rank, m in enumerate(data.get("merges", [])):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._bpe_cache = {}

    @staticmethod
    def _is_letter(ch: str) -> bool:
        return unicodedata.category(ch).startswith("L")

    @staticmethod
    def _is_number(ch: str) -> bool:
        return unicodedata.category(ch).startswith("N")

    def _pretokenize(self, text: str):
        """Pure-Python equivalent of Qwen2/DeepSeek-R1 regex pre-tokenizer."""
        out = []
        n = len(text)
        i = 0
        contractions = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
        while i < n:
            # 1. English contractions (case-insensitive)
            matched_c = False
            sub_low = text[i : i + 3].lower()
            for c in contractions:
                if sub_low.startswith(c):
                    out.append(text[i : i + len(c)])
                    i += len(c)
                    matched_c = True
                    break
            if matched_c:
                continue

            ch = text[i]
            # 2. Single digit (Qwen2 splits digits individually!)
            if self._is_number(ch):
                out.append(ch)
                i += 1
                continue

            # 3. Optional non-CRLF non-letter/number prefix + letters
            if self._is_letter(ch):
                j = i + 1
                while j < n and self._is_letter(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue

            if ch not in "\r\n" and not self._is_letter(ch) and not self._is_number(ch):
                if i + 1 < n and self._is_letter(text[i + 1]):
                    j = i + 2
                    while j < n and self._is_letter(text[j]):
                        j += 1
                    out.append(text[i:j])
                    i = j
                    continue

            # 4. Whitespace + newlines
            if ch in "\r\n":
                j = i + 1
                while j < n and text[j] in "\r\n":
                    j += 1
                out.append(text[i:j])
                i = j
                continue

            if ch.isspace():
                j = i
                while j < n and text[j].isspace() and text[j] not in "\r\n":
                    j += 1
                if j < n and text[j] in "\r\n":
                    while j < n and text[j] in "\r\n":
                        j += 1
                    out.append(text[i:j])
                    i = j
                elif j < n and j - i > 1:
                    out.append(text[i : j - 1])
                    i = j - 1
                elif ch == " " and i + 1 < n and not text[i + 1].isspace() and not self._is_letter(text[i + 1]) and not self._is_number(text[i + 1]):
                    k = i + 1
                    while k < n and not text[k].isspace() and not self._is_letter(text[k]) and not self._is_number(text[k]):
                        k += 1
                    while k < n and text[k] in "\r\n":
                        k += 1
                    out.append(text[i:k])
                    i = k
                else:
                    out.append(text[i:j])
                    i = j
                continue

            # 5. Punctuation / symbols (+ optional trailing CRLF)
            j = i + 1
            while j < n and not text[j].isspace() and not self._is_letter(text[j]) and not self._is_number(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j])
            i = j
        return out

    def _bpe(self, token: str):
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while True:
            pairs = set(zip(word, word[1:]))
            best = None
            best_rank = 10**18
            for p in pairs:
                r = self.bpe_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best = p
            if best is None:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self._bpe_cache[token] = word
        return word

    def encode_text(self, text: str):
        ids = []
        for piece in self._pretokenize(text):
            u_piece = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            for bpe_tok in self._bpe(u_piece):
                tid = self.token_to_id.get(bpe_tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in bpe_tok:
                        cid = self.token_to_id.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def build_chat_prompt(self, user_text: str, fast_answer: bool = True, max_prompt: int = 32):
        """Build DeepSeek-R1-Distill-Qwen-1.5B chat prompt token IDs."""
        prefix = [self.BOS, self.USER]
        if fast_answer:
            # Prefill empty <think>\n</think>\n so ESP32-S3 outputs the direct answer immediately!
            suffix = [self.ASSISTANT, self.THINK_START, self.NL, self.THINK_END, self.NL]
        else:
            # Full DeepSeek-R1 Chain-of-Thought reasoning mode
            suffix = [self.ASSISTANT, self.THINK_START, self.NL]
        budget = max(1, max_prompt - len(prefix) - len(suffix))
        user_ids = self.encode_text(user_text)[:budget]
        return prefix + user_ids + suffix

    def decode_token_label(self, tid: int) -> str:
        if tid < 0 or tid >= len(self.tokens):
            return f"<UNK:{tid}>"
        if tid >= 151643:
            return self.tokens[tid]
        tok = self.tokens[tid]
        bs = bytes(self.u2b[c] for c in tok if c in self.u2b)
        return bs.decode("utf-8", errors="replace")

    def decode_ids(self, ids, skip_special: bool = False) -> str:
        out_parts = []
        buf = bytearray()

        def flush_buf():
            if buf:
                out_parts.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            if tid < 0 or tid >= len(self.tokens):
                continue
            if tid >= 151643:
                flush_buf()
                if not skip_special:
                    out_parts.append(self.tokens[tid])
                continue
            tok = self.tokens[tid]
            for c in tok:
                b = self.u2b.get(c)
                if b is not None:
                    buf.append(b)
        flush_buf()
        return "".join(out_parts)
