"""OmniKV-style weighting over a short history of InfiniGen partial queries."""

WINDOW_MODES = ("window_uniform_probabilities", "window_exp_probabilities")
HISTORY = 15


class QueryWindow:
    def __init__(self, prompt):
        # prompt contains chronological [token, head, partial dimension] vectors.
        tail = prompt[-HISTORY:]
        self.buffer = prompt.new_empty((HISTORY, *prompt.shape[1:]))
        self.buffer[: len(tail)].copy_(tail)
        self.valid = len(tail)
        self.next = self.valid % HISTORY

    def reduce_and_append(self, keys, query, latest, mode):
        import torch

        # latest is the head maximum for the original one-query scoring kernel.
        previous = self.buffer[: self.valid]
        logits = torch.bmm(previous.transpose(0, 1), keys.permute(1, 2, 0))
        maxima = logits.float().softmax(-1).amax(0)
        if mode == "window_exp_probabilities":
            # Age one belongs to the newest historical query (current has age zero).
            weights = [
                2.0 ** -((self.next - 1 - slot) % HISTORY + 1)
                for slot in range(self.valid)
            ]
            combined = latest + maxima.new_tensor(weights) @ maxima
        else:
            combined = latest + maxima.sum(0)
        self.buffer[self.next].copy_(query[:, 0, :])
        self.valid = min(HISTORY, self.valid + 1)
        self.next = (self.next + 1) % HISTORY
        return combined
