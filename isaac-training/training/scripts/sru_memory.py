"""SRU/ordinary LSTM cells and sequence utilities, independent of Isaac/TorchRL."""
import torch
from torch import nn


class _GatedMemoryCell(nn.Module):
    """Shared initialization and packet/reset behavior; gate order i,f,o,g."""
    def __init__(self, input_size, hidden_size=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear_all = nn.Linear(input_size + hidden_size, 4 * hidden_size)
        nn.init.orthogonal_(self.linear_all.weight)
        with torch.no_grad():
            self.linear_all.bias[hidden_size:2 * hidden_size].copy_(1 + torch.randn(hidden_size))

    def masked_step(self, x, h, c, reset, update):
        # reset and update are [B,1], applied in that order. No measurement
        # means hold memory; repeated packets are not new observations.
        h = torch.where(reset, torch.zeros_like(h), h)
        c = torch.where(reset, torch.zeros_like(c), c)
        new_h, new_c = self(x, h, c)
        return torch.where(update, new_h, h), torch.where(update, new_c, c)


class SRULSTMCell(_GatedMemoryCell):
    """Refined-gate SRU from the supplied design; gate order i,f,o,g."""
    def __init__(self, input_size, hidden_size=256):
        super().__init__(input_size, hidden_size)
        self.transform_gate = nn.Linear(input_size, hidden_size)
        nn.init.orthogonal_(self.transform_gate.weight)

    def forward(self, x, h, c):
        i, f, o, g = self.linear_all(torch.cat((x, h), -1)).chunk(4, -1)
        i, f, o = i.sigmoid(), f.sigmoid(), o.sigmoid()
        candidate = torch.tanh(self.transform_gate(x) * g)
        keep = f.square() + 2 * i * f * (1 - f)
        c = keep * c + (1 - keep) * candidate
        return o * torch.tanh(c), c


class LSTMCell(_GatedMemoryCell):
    """Ordinary LSTM equations with the same gate initialization as SRU."""
    def forward(self, x, h, c):
        i, f, o, g = self.linear_all(torch.cat((x, h), -1)).chunk(4, -1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * c.tanh(), c


def recurrent_gae(reward, terminated, done, value, next_value, gamma=.99, lam=.95):
    """Bootstrap a truncation, but never propagate GAE into the next episode."""
    advantages = torch.zeros_like(reward)
    carry = torch.zeros_like(reward[:, 0])
    for t in reversed(range(reward.shape[1])):
        delta = reward[:, t] + gamma * (~terminated[:, t]).float() * next_value[:, t] - value[:, t]
        carry = delta + gamma * lam * (~done[:, t]).float() * carry
        advantages[:, t] = carry
    return advantages, advantages + value


def sequence_minibatches(rollout, length, num_minibatches):
    """Shuffle contiguous env/time chunks, not frames; pad the short tail.

    Initial states stay in each chunk's first sample. Reset masks within chunks
    are replayed by the caller; padding is excluded from loss and memory updates.
    """
    if len(rollout.batch_size) != 2 or length < 1 or num_minibatches < 1:
        raise ValueError("Expected [environment,time] rollout and positive sequence/batch sizes.")
    environments, steps = rollout.batch_size
    chunks = [(e, start, min(start + length, steps))
              for e in range(environments) for start in range(0, steps, length)]
    if not chunks:
        raise ValueError("Empty recurrent rollout.")
    order = torch.randperm(len(chunks)).tolist()
    # Strided partitioning keeps all chunks, including remainder minibatches.
    for batch_index in range(min(num_minibatches, len(chunks))):
        selected = [chunks[i] for i in order[batch_index::min(num_minibatches, len(chunks))]]
        max_length = max(end - start for _, start, end in selected)
        rows, masks = [], []
        for e, start, end in selected:
            indices = torch.arange(start, start + max_length, device=rollout.device)
            rows.append(rollout[e, indices.clamp_max(end - 1)])
            masks.append(indices < end)
        batch = torch.stack(rows).to_tensordict()
        batch.set("sequence_valid", torch.stack(masks))
        yield batch
