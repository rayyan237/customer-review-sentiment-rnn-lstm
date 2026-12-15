"""From-scratch Vanilla RNN and LSTM sequence classifiers in pure NumPy (forward + BPTT)."""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    pos_mask = x >= 0
    z = np.empty_like(x, dtype=np.float64)
    z[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[~pos_mask])
    z[~pos_mask] = exp_x / (1.0 + exp_x)
    return z


def bce_with_logits_loss_and_grad(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute mean binary cross-entropy loss and gradient dL/dlogits."""
    # Stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
    losses = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    loss = float(np.mean(losses))
    probs = sigmoid(logits)
    dlogits = (probs - targets) / logits.shape[0]
    return loss, dlogits


def xavier_uniform(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Glorot/Xavier uniform initialization."""
    fan_in, fan_out = shape[0], shape[1]
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape).astype(np.float64)


def orthogonal_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Orthogonal square matrix via QR decomposition for stable recurrence."""
    a = rng.normal(0.0, 1.0, size=(dim, dim))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    q *= np.sign(d)
    return q.astype(np.float64)


class BaseSequenceModel:
    """Shared parameter management, dropout, and state serialization."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float, seed: int) -> None:
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def zero_grad(self) -> None:
        for k, v in self.params.items():
            self.grads[k] = np.zeros_like(v)

    def get_weights(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_weights(self, state: dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k] = state[k].copy()


class VanillaRNNClassifier(BaseSequenceModel):
    """Basic Vanilla RNN implemented from scratch with explicit BPTT."""

    model_type = "rnn"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 48,
        hidden_dim: int = 64,
        dropout: float = 0.30,
        seed: int = 42,
    ) -> None:
        super().__init__(vocab_size, embed_dim, hidden_dim, dropout, seed)
        emb = self.rng.normal(0.0, 0.08, size=(vocab_size, embed_dim)).astype(np.float64)
        emb[0] = 0.0  # <PAD>
        self.params = {
            "embedding": emb,
            "W_ih": xavier_uniform((embed_dim, hidden_dim), self.rng),
            "W_hh": orthogonal_matrix(hidden_dim, self.rng),
            "b_h": np.zeros(hidden_dim, dtype=np.float64),
            "W_fc": xavier_uniform((hidden_dim, 1), self.rng),
            "b_fc": np.zeros(1, dtype=np.float64),
        }
        self.zero_grad()

    def forward(self, input_ids: np.ndarray, training: bool = False) -> tuple[np.ndarray, dict]:
        batch_size, seq_len = input_ids.shape
        E = self.params["embedding"]
        W_ih, W_hh, b_h = self.params["W_ih"], self.params["W_hh"], self.params["b_h"]
        W_fc, b_fc = self.params["W_fc"], self.params["b_fc"]

        emb_raw = E[input_ids]  # (B, T, D)
        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            emb_drop_mask = (self.rng.random(emb_raw.shape) < keep) / keep
            emb = emb_raw * emb_drop_mask
        else:
            emb_drop_mask = None
            emb = emb_raw

        h = np.zeros((batch_size, self.hidden_dim), dtype=np.float64)
        h_states = [h]
        h_cands = []
        masks = []

        for t in range(seq_len):
            mask = (input_ids[:, t] != 0)[:, None].astype(np.float64)
            x_t = emb[:, t, :]
            h_cand = np.tanh(x_t @ W_ih + h @ W_hh + b_h)
            h_next = mask * h_cand + (1.0 - mask) * h
            masks.append(mask)
            h_cands.append(h_cand)
            h_states.append(h_next)
            h = h_next

        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            h_drop_mask = (self.rng.random(h.shape) < keep) / keep
            h_final = h * h_drop_mask
        else:
            h_drop_mask = None
            h_final = h

        logits = (h_final @ W_fc + b_fc).squeeze(1)
        cache = {
            "input_ids": input_ids,
            "emb": emb,
            "emb_drop_mask": emb_drop_mask,
            "h_states": h_states,
            "h_cands": h_cands,
            "masks": masks,
            "h_final": h_final,
            "h_drop_mask": h_drop_mask,
        }
        return logits, cache

    def backward(self, dlogits: np.ndarray, cache: dict) -> None:
        self.zero_grad()
        input_ids = cache["input_ids"]
        batch_size, seq_len = input_ids.shape
        W_ih, W_hh = self.params["W_ih"], self.params["W_hh"]
        W_fc = self.params["W_fc"]

        dlogits_col = dlogits[:, None]
        self.grads["W_fc"] = cache["h_final"].T @ dlogits_col
        self.grads["b_fc"] = np.sum(dlogits_col, axis=0)

        dh = dlogits_col @ W_fc.T
        if cache["h_drop_mask"] is not None:
            dh = dh * cache["h_drop_mask"]

        d_emb = np.zeros_like(cache["emb"])
        for t in range(seq_len - 1, -1, -1):
            mask = cache["masks"][t]
            h_prev = cache["h_states"][t]
            h_cand = cache["h_cands"][t]
            x_t = cache["emb"][:, t, :]

            dh_cand = dh * mask
            dh_prev = dh * (1.0 - mask)
            dz = dh_cand * (1.0 - h_cand * h_cand)

            self.grads["W_ih"] += x_t.T @ dz
            self.grads["W_hh"] += h_prev.T @ dz
            self.grads["b_h"] += np.sum(dz, axis=0)

            d_emb[:, t, :] = dz @ W_ih.T
            dh = dh_prev + dz @ W_hh.T

        if cache["emb_drop_mask"] is not None:
            d_emb = d_emb * cache["emb_drop_mask"]

        np.add.at(self.grads["embedding"], input_ids, d_emb)
        self.grads["embedding"][0] = 0.0


class LSTMClassifier(BaseSequenceModel):
    """LSTM sequence classifier implemented from scratch with explicit BPTT."""

    model_type = "lstm"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 48,
        hidden_dim: int = 64,
        dropout: float = 0.30,
        seed: int = 42,
    ) -> None:
        super().__init__(vocab_size, embed_dim, hidden_dim, dropout, seed)
        emb = self.rng.normal(0.0, 0.08, size=(vocab_size, embed_dim)).astype(np.float64)
        emb[0] = 0.0
        b_gates = np.zeros(4 * hidden_dim, dtype=np.float64)
        b_gates[hidden_dim : 2 * hidden_dim] = 1.0  # Forget gate bias = +1.0

        W_hh = np.concatenate([orthogonal_matrix(hidden_dim, self.rng) for _ in range(4)], axis=1)
        self.params = {
            "embedding": emb,
            "W_ih": xavier_uniform((embed_dim, 4 * hidden_dim), self.rng),
            "W_hh": W_hh,
            "b_gates": b_gates,
            "W_fc": xavier_uniform((hidden_dim, 1), self.rng),
            "b_fc": np.zeros(1, dtype=np.float64),
        }
        self.zero_grad()

    def forward(self, input_ids: np.ndarray, training: bool = False) -> tuple[np.ndarray, dict]:
        batch_size, seq_len = input_ids.shape
        H = self.hidden_dim
        E = self.params["embedding"]
        W_ih, W_hh, b_gates = self.params["W_ih"], self.params["W_hh"], self.params["b_gates"]
        W_fc, b_fc = self.params["W_fc"], self.params["b_fc"]

        emb_raw = E[input_ids]
        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            emb_drop_mask = (self.rng.random(emb_raw.shape) < keep) / keep
            emb = emb_raw * emb_drop_mask
        else:
            emb_drop_mask = None
            emb = emb_raw

        h = np.zeros((batch_size, H), dtype=np.float64)
        c = np.zeros((batch_size, H), dtype=np.float64)
        h_states = [h]
        c_states = [c]
        step_caches = []

        for t in range(seq_len):
            mask = (input_ids[:, t] != 0)[:, None].astype(np.float64)
            x_t = emb[:, t, :]
            gates = x_t @ W_ih + h @ W_hh + b_gates

            i_t = sigmoid(gates[:, 0:H])
            f_t = sigmoid(gates[:, H : 2 * H])
            g_t = np.tanh(gates[:, 2 * H : 3 * H])
            o_t = sigmoid(gates[:, 3 * H : 4 * H])

            c_cand = f_t * c + i_t * g_t
            tanh_c_cand = np.tanh(c_cand)
            h_cand = o_t * tanh_c_cand

            c_next = mask * c_cand + (1.0 - mask) * c
            h_next = mask * h_cand + (1.0 - mask) * h

            step_caches.append((mask, i_t, f_t, g_t, o_t, tanh_c_cand))
            c_states.append(c_next)
            h_states.append(h_next)
            c, h = c_next, h_next

        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            h_drop_mask = (self.rng.random(h.shape) < keep) / keep
            h_final = h * h_drop_mask
        else:
            h_drop_mask = None
            h_final = h

        logits = (h_final @ W_fc + b_fc).squeeze(1)
        cache = {
            "input_ids": input_ids,
            "emb": emb,
            "emb_drop_mask": emb_drop_mask,
            "h_states": h_states,
            "c_states": c_states,
            "step_caches": step_caches,
            "h_final": h_final,
            "h_drop_mask": h_drop_mask,
        }
        return logits, cache

    def backward(self, dlogits: np.ndarray, cache: dict) -> None:
        self.zero_grad()
        input_ids = cache["input_ids"]
        _, seq_len = input_ids.shape
        W_ih, W_hh = self.params["W_ih"], self.params["W_hh"]
        W_fc = self.params["W_fc"]

        dlogits_col = dlogits[:, None]
        self.grads["W_fc"] = cache["h_final"].T @ dlogits_col
        self.grads["b_fc"] = np.sum(dlogits_col, axis=0)

        dh = dlogits_col @ W_fc.T
        if cache["h_drop_mask"] is not None:
            dh = dh * cache["h_drop_mask"]
        dc = np.zeros_like(dh)

        d_emb = np.zeros_like(cache["emb"])
        for t in range(seq_len - 1, -1, -1):
            mask, i_t, f_t, g_t, o_t, tanh_c_cand = cache["step_caches"][t]
            h_prev = cache["h_states"][t]
            c_prev = cache["c_states"][t]
            x_t = cache["emb"][:, t, :]

            dh_cand = dh * mask
            dc_cand = dc * mask
            dh_prev = dh * (1.0 - mask)
            dc_prev = dc * (1.0 - mask)

            do_t = dh_cand * tanh_c_cand
            dc_total = dc_cand + dh_cand * o_t * (1.0 - tanh_c_cand * tanh_c_cand)

            df_t = dc_total * c_prev
            di_t = dc_total * g_t
            dg_t = dc_total * i_t
            dc_prev = dc_prev + dc_total * f_t

            d_i_pre = di_t * i_t * (1.0 - i_t)
            d_f_pre = df_t * f_t * (1.0 - f_t)
            d_g_pre = dg_t * (1.0 - g_t * g_t)
            d_o_pre = do_t * o_t * (1.0 - o_t)
            d_gates = np.concatenate([d_i_pre, d_f_pre, d_g_pre, d_o_pre], axis=1)

            self.grads["W_ih"] += x_t.T @ d_gates
            self.grads["W_hh"] += h_prev.T @ d_gates
            self.grads["b_gates"] += np.sum(d_gates, axis=0)

            d_emb[:, t, :] = d_gates @ W_ih.T
            dh = dh_prev + d_gates @ W_hh.T
            dc = dc_prev

        if cache["emb_drop_mask"] is not None:
            d_emb = d_emb * cache["emb_drop_mask"]

        np.add.at(self.grads["embedding"], input_ids, d_emb)
        self.grads["embedding"][0] = 0.0


class AdamOptimizer:
    """Adam optimizer with global gradient clipping and L2 weight decay."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        # Global norm clipping
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        total_norm = np.sqrt(total_sq)
        clip_coef = min(1.0, self.grad_clip / (total_norm + 1e-6))

        bias_corr1 = 1.0 - self.beta1**self.t
        bias_corr2 = 1.0 - self.beta2**self.t

        for k, param in params.items():
            g = grads[k] * clip_coef
            if self.weight_decay > 0.0 and not k.startswith("b_"):
                g = g + self.weight_decay * param

            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[k] / bias_corr1
            v_hat = self.v[k] / bias_corr2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        if "embedding" in params:
            params["embedding"][0] = 0.0


def build_model(
    model_type: str,
    vocab_size: int,
    embed_dim: int = 48,
    hidden_dim: int = 64,
    dropout: float = 0.30,
    seed: int = 42,
) -> VanillaRNNClassifier | LSTMClassifier:
    """Instantiate either VanillaRNNClassifier or LSTMClassifier."""
    if model_type == "rnn":
        return VanillaRNNClassifier(vocab_size, embed_dim, hidden_dim, dropout, seed)
    if model_type == "lstm":
        return LSTMClassifier(vocab_size, embed_dim, hidden_dim, dropout, seed)
    raise ValueError(f"Unknown model_type: {model_type}")
