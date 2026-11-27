"""Generador del protocolo estándar Conners' CPT-II (360 ensayos) y modo demo."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from enum import StrEnum

# Letras Go (sin 'X') y mapeo a códigos numéricos enteros para compatibilidad CSV
GO_LETTERS: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "H",
    "J",
    "K",
    "L",
    "M",
    "O",
    "P",
    "R",
    "S",
    "T",
    "U",
    "V",
    "Y",
    "Z",
)
NOGO_LETTER = "X"
LETTER_TO_CODE: dict[str, int] = {
    letter: idx + 1 for idx, letter in enumerate(GO_LETTERS)
}
LETTER_TO_CODE[NOGO_LETTER] = 24

STIMULUS_DURATION_MS = 250
STANDARD_ISIS_MS: tuple[int, ...] = (1000, 2000, 4000)


class CPTMode(StrEnum):
    """Modos de ejecución soportados."""

    FULL = "full"
    DEMO = "demo"


@dataclass(frozen=True)
class TrialSpec:
    """Especificación de un ensayo individual de CPT-II."""

    trial_index: int
    block: int
    subblock: int
    isi_ms: int
    stimulus_duration_ms: int
    letter: str
    stimulus_code: int
    is_nogo: bool

    def to_dict(self) -> dict[str, int | str | bool]:
        return asdict(self)


def generate_cpt_session(
    mode: CPTMode = CPTMode.FULL,
    seed: int | None = None,
) -> list[TrialSpec]:
    """Genera la secuencia de ensayos del CPT-II.

    - Modo `full`: 6 bloques x 3 sub-bloques x 20 ensayos = 360 ensayos (~14 min).
      Cada sub-bloque tiene 18 estímulos Go (90%) y 2 estímulos No-Go 'X' (10%),
      con ISIs de 1000, 2000 y 4000 ms permutados por bloque.
    - Modo `demo`: 2 bloques x 3 sub-bloques x 10 ensayos = 60 ensayos (~2.3 min).
      Cada sub-bloque tiene 9 estímulos Go (90%) y 1 estímulo No-Go 'X' (10%).
    """
    rng = random.Random(seed)

    if mode == CPTMode.FULL:
        n_blocks = 6
        trials_per_subblock = 20
        nogo_per_subblock = 2
    else:
        n_blocks = 2
        trials_per_subblock = 10
        nogo_per_subblock = 1

    trials: list[TrialSpec] = []
    trial_idx = 1

    for block in range(1, n_blocks + 1):
        isis = list(STANDARD_ISIS_MS)
        rng.shuffle(isis)

        for subblock_offset, isi_ms in enumerate(isis, start=1):
            n_go = trials_per_subblock - nogo_per_subblock
            letters = [NOGO_LETTER] * nogo_per_subblock + [
                rng.choice(GO_LETTERS) for _ in range(n_go)
            ]
            rng.shuffle(letters)

            for letter in letters:
                trials.append(
                    TrialSpec(
                        trial_index=trial_idx,
                        block=block,
                        subblock=(block - 1) * len(isis) + subblock_offset,
                        isi_ms=isi_ms,
                        stimulus_duration_ms=STIMULUS_DURATION_MS,
                        letter=letter,
                        stimulus_code=LETTER_TO_CODE[letter],
                        is_nogo=(letter == NOGO_LETTER),
                    )
                )
                trial_idx += 1

    return trials
