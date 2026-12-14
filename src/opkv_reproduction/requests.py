"""Request/sequence identity at the worker boundary, independent of GPU blocks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestStep:
    prefill: tuple[tuple[str, int], ...]
    decode: tuple[tuple[str, int], ...]
    retired: frozenset[tuple[str, int]]


class RequestRegistry:
    def __init__(self):
        self.known: set[tuple[str, int]] = set()

    def begin(self, mapping, *, num_prefills, finished=()):
        owners = tuple(
            (request, seq)
            for request, sequences in mapping.items()
            for seq in sequences
        )
        if any(
            not isinstance(r, str) or type(s) is not int or s < 0 for r, s in owners
        ):
            raise ValueError(
                "request IDs must be strings and sequence IDs nonnegative integers"
            )
        if len(set(owners)) != len(owners):
            raise ValueError("duplicate request/sequence identity")
        if type(num_prefills) is not int or not 0 <= num_prefills <= len(owners):
            raise ValueError("prefill count does not match request ordering")
        finished = set(finished)
        if any(r in finished for r, _ in owners):
            raise ValueError("finished request appears in the current batch")
        prefill = owners[:num_prefills]
        retired = {owner for owner in self.known if owner[0] in finished}
        # Re-prefill invalidates stored layer state (e.g. recompute preemption).
        retired.update(set(prefill) & self.known)
        self.known.difference_update(retired)
        self.known.update(owners)
        return RequestStep(prefill, owners[num_prefills:], frozenset(retired))
