#!/usr/bin/env python3
"""Vocabulary of the model for the local API server: text <-> token ids, CPU only.

Binds libllama.so of the installed llama.cpp build (b12531) with ctypes and loads the GGUF with
`vocab_only` (metadata and vocabulary, no weights). Only the CPU backend library is loaded
(ggml_backend_load of one libggml-cpu-*.so) and the model is opened with an EMPTY device list and
n_gpu_layers = 0, the same way tools/llama_dump.cpp does it: no Vulkan backend is ever created, the GPU
is not touched.

The struct below mirrors `struct llama_model_params` of llama.cpp b12531 (include/llama.h). A different
llama.cpp version may have another layout: `Vocab` checks the defaults it reads back and refuses to go on
when they look wrong.

  python3 -I server/manito_vocab.py tokenize "text"      (prints ids)
  python3 -I server/manito_vocab.py template             (prints the chat template stored in the GGUF)
"""
import ctypes, os, sys, threading

HOME = os.path.expanduser("~")
DEFAULT_LIB_DIR = os.environ.get("MANITO_LLAMA_DIR", f"{HOME}/opt/llama-b12531/llama-b12531")
DEFAULT_GGUF = os.environ.get("MANITO_GGUF", f"{HOME}/models/qwen3.8-27b/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")
DEFAULT_CPU_LIB = os.environ.get("GGML_CPU_LIB", "libggml-cpu-haswell.so")


class ModelParams(ctypes.Structure):   # struct llama_model_params, llama.cpp b12531
    _fields_ = [("devices", ctypes.c_void_p), ("tensor_buft_overrides", ctypes.c_void_p),
                ("n_gpu_layers", ctypes.c_int32), ("split_mode", ctypes.c_int), ("load_mode", ctypes.c_int),
                ("lazy_mode", ctypes.c_int), ("main_gpu", ctypes.c_int32), ("tensor_split", ctypes.c_void_p),
                ("progress_callback", ctypes.c_void_p), ("progress_callback_user_data", ctypes.c_void_p),
                ("kv_overrides", ctypes.c_void_p),
                ("vocab_only", ctypes.c_bool), ("check_tensors", ctypes.c_bool), ("use_extra_bufts", ctypes.c_bool),
                ("no_host", ctypes.c_bool), ("no_alloc", ctypes.c_bool), ("load_mtp", ctypes.c_bool)]


LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


class VocabError(Exception):
    pass


class Vocab:
    """Tokenizer of one GGUF. Thread safe (one lock around the C calls)."""

    def __init__(self, gguf=DEFAULT_GGUF, lib_dir=DEFAULT_LIB_DIR, cpu_lib=DEFAULT_CPU_LIB, quiet=True):
        if not os.path.isfile(gguf): raise VocabError(f"model file not found: {gguf}")
        cpu_path = cpu_lib if os.path.isabs(cpu_lib) else os.path.join(lib_dir, cpu_lib)
        for p in (os.path.join(lib_dir, "libllama.so"), os.path.join(lib_dir, "libggml.so"), cpu_path):
            if not os.path.isfile(p): raise VocabError(f"library not found: {p}")
        self._lock = threading.Lock()
        # libggml-base and libggml first with RTLD_GLOBAL, so that libllama and the CPU backend resolve against them
        self._base = ctypes.CDLL(os.path.join(lib_dir, "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
        self._ggml = ctypes.CDLL(os.path.join(lib_dir, "libggml.so"), mode=ctypes.RTLD_GLOBAL)
        L = self._lib = ctypes.CDLL(os.path.join(lib_dir, "libllama.so"), mode=ctypes.RTLD_GLOBAL)
        self._log_lines = []
        if quiet:   # keep the library's loading messages out of the server's output (kept for error reports)
            self._log_cb = LOG_CALLBACK(lambda level, text, user: self._log_lines.append(text) if len(self._log_lines) < 2000 else None)
            L.llama_log_set.argtypes = [LOG_CALLBACK, ctypes.c_void_p]; L.llama_log_set.restype = None
            L.llama_log_set(self._log_cb, None)
        self._ggml.ggml_backend_load.argtypes = [ctypes.c_char_p]; self._ggml.ggml_backend_load.restype = ctypes.c_void_p
        if not self._ggml.ggml_backend_load(cpu_path.encode()):   # the CPU backend only; never ggml_backend_load_all
            raise VocabError(f"could not load the CPU backend {cpu_path}")
        L.llama_backend_init.argtypes = []; L.llama_backend_init.restype = None
        L.llama_model_default_params.argtypes = []; L.llama_model_default_params.restype = ModelParams
        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p, ModelParams]; L.llama_model_load_from_file.restype = ctypes.c_void_p
        L.llama_model_free.argtypes = [ctypes.c_void_p]; L.llama_model_free.restype = None
        L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]; L.llama_model_get_vocab.restype = ctypes.c_void_p
        L.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]; L.llama_vocab_n_tokens.restype = ctypes.c_int32
        L.llama_vocab_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]; L.llama_vocab_is_eog.restype = ctypes.c_bool
        L.llama_vocab_is_control.argtypes = [ctypes.c_void_p, ctypes.c_int32]; L.llama_vocab_is_control.restype = ctypes.c_bool
        L.llama_vocab_get_text.argtypes = [ctypes.c_void_p, ctypes.c_int32]; L.llama_vocab_get_text.restype = ctypes.c_char_p
        L.llama_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool]
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool]
        L.llama_token_to_piece.restype = ctypes.c_int32
        L.llama_model_chat_template.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; L.llama_model_chat_template.restype = ctypes.c_char_p
        L.llama_model_meta_val_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]; L.llama_model_meta_val_str.restype = ctypes.c_int32
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        # layout check: the defaults of b12531 (no devices, no callbacks, booleans 0/1)
        if mp.devices or mp.kv_overrides or mp.vocab_only or mp.split_mode not in (0, 1, 2, 3) or mp.load_mode not in (-1, 0, 1, 2, 3, 4) or mp.lazy_mode not in (0, 1, 2):
            raise VocabError("llama_model_params does not look like llama.cpp b12531 (struct layout changed?)")
        self._no_devices = (ctypes.c_void_p * 1)(None)   # NULL-terminated EMPTY list: no GPU backend device
        mp.devices = ctypes.cast(self._no_devices, ctypes.c_void_p); mp.n_gpu_layers = 0; mp.vocab_only = True; mp.load_mtp = False
        self._model = L.llama_model_load_from_file(gguf.encode(), mp)
        if not self._model: raise VocabError(f"could not open the vocabulary of {gguf}: " + "".join(t.decode("utf-8", "replace") for t in self._log_lines[-5:]))
        self._vocab = L.llama_model_get_vocab(self._model)
        self.n_tokens = L.llama_vocab_n_tokens(self._vocab)
        self.gguf = gguf
        self._pieces = {}

    def meta(self, key):
        n = self._lib.llama_model_meta_val_str(self._model, key.encode(), None, 0)
        if n < 0: return None
        buf = ctypes.create_string_buffer(n + 1); self._lib.llama_model_meta_val_str(self._model, key.encode(), buf, n + 1)
        return buf.value.decode("utf-8", "replace")

    def chat_template(self):
        t = self._lib.llama_model_chat_template(self._model, None)
        return t.decode("utf-8") if t else None

    def tokenize(self, text, special=True):
        """Text -> ids. special=True: control tokens written in the text (<|im_start|> ...) become their ids.
        No BOS/EOS is added (the chat template writes every token it needs)."""
        data = text.encode("utf-8")
        if not data: return []
        with self._lock:
            cap = len(data) + 16; buf = (ctypes.c_int32 * cap)()
            n = self._lib.llama_tokenize(self._vocab, data, len(data), buf, cap, False, special)
            if n < 0:
                cap = -n; buf = (ctypes.c_int32 * cap)(); n = self._lib.llama_tokenize(self._vocab, data, len(data), buf, cap, False, special)
            if n < 0: raise VocabError("tokenization failed")
            return list(buf[:n])

    def piece(self, token):
        """Bytes of one token (control tokens rendered as their text). May be a part of a UTF-8 character."""
        p = self._pieces.get(token)
        if p is None:
            if not 0 <= token < self.n_tokens: raise VocabError(f"token id {token} outside the vocabulary")
            with self._lock:
                buf = ctypes.create_string_buffer(64); n = self._lib.llama_token_to_piece(self._vocab, token, buf, 64, 0, True)
                if n < 0:
                    buf = ctypes.create_string_buffer(-n); n = self._lib.llama_token_to_piece(self._vocab, token, buf, -n, 0, True)
                p = self._pieces[token] = buf.raw[:n]
        return p

    def detokenize_bytes(self, tokens):
        return b"".join(self.piece(t) for t in tokens)

    def detokenize(self, tokens):
        return self.detokenize_bytes(tokens).decode("utf-8", "replace")

    def is_end(self, token):
        return bool(self._lib.llama_vocab_is_eog(self._vocab, token))

    def is_control(self, token):
        return bool(self._lib.llama_vocab_is_control(self._vocab, token))

    def token_id(self, text):
        """Id of a control token given as text, or None when the text is not exactly one token."""
        ids = self.tokenize(text, special=True)
        return ids[0] if len(ids) == 1 else None


class Utf8Stream:
    """Collects token pieces and gives back only whole characters (a token may end in the middle of one)."""

    def __init__(self):
        self._pending = b""

    def feed(self, data):
        data = self._pending + data
        cut = len(data)
        # look at the last (up to 3) bytes: an unfinished multi-byte sequence stays pending
        for back in range(1, min(4, len(data)) + 1):
            b = data[-back]
            if b & 0xC0 == 0x80: continue                      # continuation byte: keep looking for its lead byte
            need = 2 if b & 0xE0 == 0xC0 else 3 if b & 0xF0 == 0xE0 else 4 if b & 0xF8 == 0xF0 else 1
            if need > back: cut = len(data) - back             # the lead byte's sequence is not complete yet
            break
        self._pending = data[cut:]
        return data[:cut].decode("utf-8", "replace")

    def flush(self):
        data, self._pending = self._pending, b""
        return data.decode("utf-8", "replace")


if __name__ == "__main__":
    v = Vocab()
    if len(sys.argv) > 2 and sys.argv[1] == "tokenize": print(v.tokenize(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "template": print(v.chat_template())
    else: print(__doc__)
