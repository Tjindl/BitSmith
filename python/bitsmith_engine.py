"""
BitSmith — Python wrapper around the C++ inference engine.

Exposes ``BitSmithEngine``, which loads a .weights file produced by
``export_weights.py`` and runs a GPT-2 INT4 forward pass via the
NEON SIMD (or scalar fallback) C++ kernel.

Quick start::

    from python.bitsmith_engine import BitSmithEngine

    engine = BitSmithEngine("model.weights")
    print(engine.device_info())           # "NEON" on Apple Silicon
    logits = engine.forward([15496])      # one token ("Hello")
    print(len(logits))                    # 50257

    # Or use the built-in greedy generator:
    text = engine.generate("The meaning of life is", max_new_tokens=50)
    print(text)
"""

import os
import sys

# The compiled .so lives in the same directory as this file (python/).
_this_dir = os.path.dirname(os.path.abspath(__file__))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

try:
    from bitsmith_cpp import BitSmithEngine as _CppEngine
except ImportError as exc:
    raise ImportError(
        "bitsmith_cpp extension not found. Build it first:\n"
        "  make engine\n"
        "(Requires CMake, a C++17 compiler, and pybind11.)"
    ) from exc


class BitSmithEngine:
    """
    Python wrapper around the C++ BitSmithEngine.

    Parameters
    ----------
    weights_path : str
        Path to a .weights file written by ``export_weights.py``.
    """

    def __init__(self, weights_path: str) -> None:
        self._engine = _CppEngine()
        self._engine.load(weights_path)

    # ── Core API ──────────────────────────────────────────────────────────────

    def forward(self, token_ids: list) -> list:
        """
        Run a single forward pass.

        Parameters
        ----------
        token_ids : list[int]
            Input token IDs (sequence length ≤ max_seq_len).

        Returns
        -------
        list[float]
            Logits at the last token position, shape [vocab_size].
        """
        return self._engine.forward(token_ids)

    def device_info(self) -> str:
        """Returns ``'NEON'`` on Apple Silicon / ARM64, ``'scalar'`` otherwise."""
        return self._engine.device_info()

    # ── Model config properties ───────────────────────────────────────────────

    @property
    def n_layers(self) -> int:
        return self._engine.n_layers()

    @property
    def n_heads(self) -> int:
        return self._engine.n_heads()

    @property
    def d_model(self) -> int:
        return self._engine.d_model()

    @property
    def vocab_size(self) -> int:
        return self._engine.vocab_size()

    @property
    def bits(self) -> int:
        return self._engine.bits()

    @property
    def group_size(self) -> int:
        return self._engine.group_size()

    # ── Greedy text generation ────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        tokenizer=None,
    ) -> str:
        """
        Greedy-decode up to ``max_new_tokens`` tokens from ``prompt``.

        Parameters
        ----------
        prompt : str
            The input text prompt.
        max_new_tokens : int
            Maximum number of new tokens to generate.
        tokenizer : optional
            A HuggingFace tokenizer instance.  If ``None``, ``GPT2Tokenizer``
            is imported automatically from ``transformers``.

        Returns
        -------
        str
            The full decoded text (prompt + generated continuation).
        """
        if tokenizer is None:
            try:
                from transformers import GPT2Tokenizer
                tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for generate().  "
                    "Install it with: pip install transformers"
                ) from exc

        token_ids = tokenizer.encode(prompt)

        for _ in range(max_new_tokens):
            logits = self.forward(token_ids)
            next_id = max(range(len(logits)), key=lambda i: logits[i])
            token_ids.append(next_id)
            if next_id == tokenizer.eos_token_id:
                break

        return tokenizer.decode(token_ids)

    # ─────────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return repr(self._engine)
