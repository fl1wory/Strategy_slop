"""PCG32 (XSH-RR) — the PRNG named by data/schemas/training_checkpoint.schema.json.

Used for everything the trainer decides itself (match seeds, opponent and side choice), so
a run can be resumed bit-exactly from the state stored in the checkpoint manifest.
"""

from __future__ import annotations

_MASK64 = (1 << 64) - 1
_MULT = 6364136223846793005


class PCG32:
    def __init__(self, seed: int = 42, stream: int = 54):
        self.state = 0
        self.inc = ((stream << 1) | 1) & _MASK64
        self.next_u32()
        self.state = (self.state + seed) & _MASK64
        self.next_u32()

    def next_u32(self) -> int:
        old = self.state
        self.state = (old * _MULT + self.inc) & _MASK64
        xorshifted = (((old >> 18) ^ old) >> 27) & 0xFFFFFFFF
        rot = old >> 59
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & 0xFFFFFFFF

    def next_u64(self) -> int:
        return (self.next_u32() << 32) | self.next_u32()

    def randint(self, n: int) -> int:
        """Uniform integer in [0, n) (rejection sampling, no modulo bias)."""
        if n <= 0:
            raise ValueError("n must be positive")
        threshold = (-n) % (1 << 32) % n
        while True:
            r = self.next_u32()
            if r >= threshold:
                return r % n

    def random(self) -> float:
        return self.next_u32() / 4294967296.0

    def choice_weighted(self, weights: list[float]) -> int:
        total = sum(weights)
        x = self.random() * total
        for i, w in enumerate(weights):
            x -= w
            if x < 0:
                return i
        return len(weights) - 1

    # checkpoint (de)serialisation
    def state_dict(self) -> dict:
        return {"algorithm": "pcg32", "state_hex": f"0x{self.state:016x}", "inc_hex": f"0x{self.inc:016x}"}

    @classmethod
    def from_state(cls, d: dict) -> "PCG32":
        r = cls.__new__(cls)
        r.state = int(d["state_hex"], 16)
        r.inc = int(d["inc_hex"], 16)
        return r
