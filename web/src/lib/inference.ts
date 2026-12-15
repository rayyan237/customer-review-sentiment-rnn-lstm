export interface ModelExport {
  model_type: "rnn" | "lstm";
  vocab_size: number;
  max_seq_len: number;
  embed_dim: number;
  hidden_dim: number;
  weights: Record<string, number[] | number[][]>;
}

export interface WeightsBundle {
  max_seq_len: number;
  token_to_id: Record<string, number>;
  rnn: ModelExport;
  lstm: ModelExport;
}

export interface PredictionResult {
  label: "Positive" | "Negative";
  positiveProb: number;
  negativeProb: number;
  confidence: number;
  latencyMs: number;
}

export interface TokenDisplay {
  token: string;
  id: number;
  known: boolean;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    return 1 / (1 + Math.exp(-x));
  }
  const ex = Math.exp(x);
  return ex / (1 + ex);
}

export function tokenizeText(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9']+|[!?]/g) ?? [];
}

export function encodeTokens(
  text: string,
  tokenToId: Record<string, number>,
  maxSeqLen: number
): { ids: number[]; details: TokenDisplay[]; truncatedCount: number } {
  const rawTokens = tokenizeText(text);
  const sliced = rawTokens.slice(0, maxSeqLen);
  const unkId = tokenToId["<UNK>"] ?? 1;

  const details: TokenDisplay[] = sliced.map((token) => {
    const known = Object.prototype.hasOwnProperty.call(tokenToId, token);
    return {
      token,
      id: known ? tokenToId[token] : unkId,
      known,
    };
  });

  return {
    ids: details.map((d) => d.id),
    details,
    truncatedCount: Math.max(0, rawTokens.length - maxSeqLen),
  };
}

export function predictVanillaRNN(
  tokenIds: number[],
  model: ModelExport
): PredictionResult {
  const start = performance.now();
  const H = model.hidden_dim;
  const D = model.embed_dim;
  const E = model.weights.embedding as number[][];
  const W_ih = model.weights.W_ih as number[][];
  const W_hh = model.weights.W_hh as number[][];
  const b_h = model.weights.b_h as number[];
  const W_fc = model.weights.W_fc as number[][];
  const b_fc = model.weights.b_fc as number[];

  let h = new Float64Array(H);
  const nextH = new Float64Array(H);

  for (let t = 0; t < tokenIds.length; t++) {
    const id = tokenIds[t];
    if (id === 0) continue;
    const x = E[id];
    for (let j = 0; j < H; j++) {
      let z = b_h[j];
      for (let i = 0; i < D; i++) {
        z += x[i] * W_ih[i][j];
      }
      for (let k = 0; k < H; k++) {
        z += h[k] * W_hh[k][j];
      }
      nextH[j] = Math.tanh(z);
    }
    h.set(nextH);
  }

  let logit = b_fc[0];
  for (let j = 0; j < H; j++) {
    logit += h[j] * W_fc[j][0];
  }
  const positiveProb = sigmoid(logit);
  const negativeProb = 1 - positiveProb;
  const label = positiveProb >= 0.5 ? "Positive" : "Negative";

  return {
    label,
    positiveProb,
    negativeProb,
    confidence: Math.max(positiveProb, negativeProb),
    latencyMs: Math.max(0.01, performance.now() - start),
  };
}

export function predictLSTM(
  tokenIds: number[],
  model: ModelExport
): PredictionResult {
  const start = performance.now();
  const H = model.hidden_dim;
  const D = model.embed_dim;
  const E = model.weights.embedding as number[][];
  const W_ih = model.weights.W_ih as number[][];
  const W_hh = model.weights.W_hh as number[][];
  const b_gates = model.weights.b_gates as number[];
  const W_fc = model.weights.W_fc as number[][];
  const b_fc = model.weights.b_fc as number[];

  const h = new Float64Array(H);
  const c = new Float64Array(H);
  const gates = new Float64Array(4 * H);

  for (let t = 0; t < tokenIds.length; t++) {
    const id = tokenIds[t];
    if (id === 0) continue;
    const x = E[id];

    for (let g = 0; g < 4 * H; g++) {
      let sum = b_gates[g];
      for (let i = 0; i < D; i++) {
        sum += x[i] * W_ih[i][g];
      }
      for (let k = 0; k < H; k++) {
        sum += h[k] * W_hh[k][g];
      }
      gates[g] = sum;
    }

    for (let j = 0; j < H; j++) {
      const i_t = sigmoid(gates[j]);
      const f_t = sigmoid(gates[H + j]);
      const g_t = Math.tanh(gates[2 * H + j]);
      const o_t = sigmoid(gates[3 * H + j]);
      const c_new = f_t * c[j] + i_t * g_t;
      c[j] = c_new;
      h[j] = o_t * Math.tanh(c_new);
    }
  }

  let logit = b_fc[0];
  for (let j = 0; j < H; j++) {
    logit += h[j] * W_fc[j][0];
  }
  const positiveProb = sigmoid(logit);
  const negativeProb = 1 - positiveProb;
  const label = positiveProb >= 0.5 ? "Positive" : "Negative";

  return {
    label,
    positiveProb,
    negativeProb,
    confidence: Math.max(positiveProb, negativeProb),
    latencyMs: Math.max(0.01, performance.now() - start),
  };
}
