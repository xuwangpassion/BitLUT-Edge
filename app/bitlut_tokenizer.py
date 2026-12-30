#!/usr/bin/env python3
"""Pure-stdlib Qwen2.5 tokenizer (byte-level BPE + Qwen split pre-tokenizer).

Drop-in replacement for the small slice of the HuggingFace ``tokenizers`` API
used by the BitLUT chat app (``encode(text).ids`` / ``decode(ids, skip_special_tokens=True)``).
It has zero third-party dependencies, so the app runs on a stock macOS Python 3.

Only the pieces needed by Qwen2.5's tokenizer.json are implemented:
  * NFC normalizer
  * Split pre-tokenizer with the Qwen regex + ByteLevel pre-tokenizer
  * BPE model (vocab + merges)
  * Added / special tokens
  * ByteLevel decoder
"""
import json
import unicodedata

# ---------------------------------------------------------------------------
# GPT-2 style byte <-> unicode table (matches tokenizers' ByteLevel)
# ---------------------------------------------------------------------------
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Unicode White_Space property (what Rust's regex `\s` matches).
_WHITESPACE = frozenset(
    [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680]
    + list(range(0x2000, 0x200B))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _is_space(ch):
    return ord(ch) in _WHITESPACE


def _is_letter(ch):
    return ch.isalpha()


def _is_number(ch):
    # \p{N} = Unicode categories Nd, Nl, No. (str.isnumeric() alone is broader:
    # it is also true for letter categories such as "三", which must be letters.)
    if ch < "\x80":
        return "0" <= ch <= "9"
    return unicodedata.category(ch) in ("Nd", "Nl", "No")


def _qwen_split(text):
    """Reproduce the Qwen Split pre-tokenizer:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|
     ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    """
    pieces = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]

        # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'" and i + 1 < n:
            low = text[i + 1:i + 3].lower()
            matched = None
            for c in _CONTRACTIONS:
                if low.startswith(c[1:]):
                    matched = c
                    break
            if matched:
                pieces.append(text[i:i + len(matched)])
                i += len(matched)
                continue

        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_letter(ch):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if ch != "\r" and ch != "\n" and not _is_number(ch) and i + 1 < n and _is_letter(text[i + 1]):
            j = i + 2
            while j < n and _is_letter(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 3. \p{N}
        if _is_number(ch):
            pieces.append(ch)
            i += 1
            continue

        # 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        k = i + 1 if ch == " " else i
        if k < n and not _is_space(text[k]) and not _is_letter(text[k]) and not _is_number(text[k]):
            j = k + 1
            while j < n and not _is_space(text[j]) and not _is_letter(text[j]) and not _is_number(text[j]):
                j += 1
            while j < n and (text[j] == "\r" or text[j] == "\n"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # Remaining alternatives only apply to whitespace.
        if _is_space(ch):
            j = i
            while j < n and _is_space(text[j]):
                j += 1

            # 5. \s*[\r\n]+  -> through the last newline inside the whitespace run
            last_nl = -1
            for k2 in range(j - 1, i - 1, -1):
                if text[k2] == "\r" or text[k2] == "\n":
                    last_nl = k2
                    break
            if last_nl != -1:
                pieces.append(text[i:last_nl + 1])
                i = last_nl + 1
                continue

            # 6. \s+(?!\S)  -> all but the last whitespace char if followed by non-space
            if j == n or j - i == 1:
                pieces.append(text[i:j])
                i = j
                continue
            pieces.append(text[i:j - 1])
            i = j - 1
            continue

        # 7. Fallback (every character is covered by the regex above).
        pieces.append(ch)
        i += 1
    return pieces


class _Encoding(object):
    __slots__ = ("ids",)

    def __init__(self, ids):
        self.ids = ids


class QwenTokenizer(object):
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = data["model"]
        if model.get("type") != "BPE":
            raise ValueError("unsupported tokenizer model type: %r" % (model.get("type"),))

        self.vocab = model["vocab"]
        self.merges = {}
        merges = model.get("merges") or []
        for rank, m in enumerate(merges):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merges[(a, b)] = rank
        self.byte_fallback = bool(model.get("byte_fallback", False))

        # Added tokens (special + non-special).
        self.added_by_content = {}
        self.added_by_id = {}
        for t in data.get("added_tokens") or []:
            content = t["content"]
            tid = int(t["id"])
            special = bool(t.get("special", False))
            self.added_by_content[content] = (tid, special, content)
            self.added_by_id[tid] = (content, special)
        self._max_added_len = max([len(c) for c in self.added_by_content] or [0])
        self._added_first_chars = set(c[0] for c in self.added_by_content)
        self.special_ids = set(tid for tid, (_, sp) in self.added_by_id.items() if sp)

        # Reverse vocab for decoding.
        self._id_to_piece = [None] * (max(self.vocab.values()) + 1 if self.vocab else 0)
        for piece, tid in self.vocab.items():
            if tid >= len(self._id_to_piece):
                self._id_to_piece.extend([None] * (tid + 1 - len(self._id_to_piece)))
            self._id_to_piece[tid] = piece

        self._piece_bytes_cache = {}
        self._word_cache = {}

    # -- added tokens ------------------------------------------------------
    def _split_added(self, text):
        """Split text into (is_added, text, added_info_or_None) segments,
        matching tokenizers' leftmost-longest added-token extraction."""
        if not self.added_by_content or not any(c in text for c in self._added_first_chars):
            return [(False, text, None)]
        out = []
        n = len(text)
        start = 0
        i = 0
        while i < n:
            if text[i] in self._added_first_chars:
                best = None
                max_len = min(self._max_added_len, n - i)
                for L in range(max_len, 0, -1):
                    cand = text[i:i + L]
                    if cand in self.added_by_content:
                        best = self.added_by_content[cand]
                        break
                if best is not None:
                    if i > start:
                        out.append((False, text[start:i], None))
                    out.append((True, text[i:i + len(best[2])], best))
                    i += len(best[2])
                    start = i
                    continue
            i += 1
        if start < n:
            out.append((False, text[start:], None))
        return out

    # -- BPE ---------------------------------------------------------------
    def _bpe(self, word):
        """BPE over a byte-level encoded word string; returns tuple of ids."""
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached
        vocab = self.vocab
        if word in vocab:
            res = (vocab[word],)
            self._word_cache[word] = res
            return res
        symbols = list(word)
        merges = self.merges
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(a + b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        ids = []
        for s in symbols:
            tid = vocab.get(s)
            if tid is None:
                if self.byte_fallback:
                    for byte in s.encode("utf-8"):
                        enc = _BYTE_ENCODER[byte]
                        tid2 = vocab.get(enc)
                        if tid2 is not None:
                            ids.append(tid2)
                        else:
                            tid3 = vocab.get("<0x%02X>" % byte)
                            if tid3 is not None:
                                ids.append(tid3)
                # Otherwise drop unknown pieces (same as model without unk).
            else:
                ids.append(tid)
        res = tuple(ids)
        self._word_cache[word] = res
        return res

    def _encode_plain(self, text):
        ids = []
        for piece in _qwen_split(text):
            word = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            ids.extend(self._bpe(word))
        return ids

    def encode(self, text, add_special_tokens=False):
        text = unicodedata.normalize("NFC", text)
        ids = []
        for is_added, seg, info in self._split_added(text):
            if is_added:
                ids.append(info[0])
            elif seg:
                ids.extend(self._encode_plain(seg))
        return _Encoding(ids)

    # -- decoding ----------------------------------------------------------
    def _piece_bytes(self, piece):
        b = self._piece_bytes_cache.get(piece)
        if b is None:
            try:
                b = bytes(_BYTE_DECODER[c] for c in piece)
            except KeyError:
                b = piece.encode("utf-8", errors="replace")
            self._piece_bytes_cache[piece] = b
        return b

    def is_special(self, tid):
        info = self.added_by_id.get(tid)
        return bool(info is not None and info[1])

    def token_bytes(self, tid):
        """Raw UTF-8 bytes for a vocab token id (None for special/skip)."""
        if tid in self.added_by_id:
            content, special = self.added_by_id[tid]
            if special:
                return None
            return content.encode("utf-8")
        if 0 <= tid < len(self._id_to_piece):
            piece = self._id_to_piece[tid]
            if piece is not None:
                return self._piece_bytes(piece)
        return None

    def decode(self, ids, skip_special_tokens=True):
        parts = []
        buf = bytearray()

        def flush():
            if buf:
                parts.append(bytes(buf).decode("utf-8", errors="replace"))
                del buf[:]

        for tid in ids:
            tid = int(tid)
            if tid in self.added_by_id:
                content, special = self.added_by_id[tid]
                if special and skip_special_tokens:
                    continue
                flush()
                parts.append(content)
                continue
            b = self.token_bytes(tid)
            if b:
                buf.extend(b)
        flush()
        return "".join(parts)

    def stream_decoder(self):
        return StreamDecoder(self)


class StreamDecoder(object):
    """Incremental UTF-8 safe decoder for token-by-token streaming."""

    def __init__(self, tok):
        self.tok = tok
        self.pending = b""

    def feed(self, tid):
        b = self.tok.token_bytes(int(tid))
        if not b:
            return ""
        data = self.pending + b
        try:
            text = data.decode("utf-8")
            self.pending = b""
            return text
        except UnicodeDecodeError as e:
            # Incomplete trailing multibyte sequence: keep it for the next token.
            if e.reason in ("unexpected end of data", "invalid continuation byte") and e.start >= len(data) - 3:
                # Verify the prefix itself decodes cleanly; if not, fall through
                # to lossy decoding so we never stall on genuinely bad bytes.
                try:
                    prefix = data[:e.start].decode("utf-8")
                except UnicodeDecodeError:
                    self.pending = b""
                    return data.decode("utf-8", errors="replace")
                self.pending = data[e.start:]
                return prefix
            self.pending = b""
            return data.decode("utf-8", errors="replace")

    def flush(self):
        if not self.pending:
            return ""
        text = self.pending.decode("utf-8", errors="replace")
        self.pending = b""
        return text


__all__ = ["QwenTokenizer", "StreamDecoder"]
