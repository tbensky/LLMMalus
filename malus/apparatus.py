"""The optical bench apparatus: disassemble-able rail, bulb knob, two rotatable
optical elements (polarizers A and B), and a photodetector.

This is the only module that knows what the experiment physically is. The
helper commands talk only to the `Apparatus` interface below, so swapping the
simulation for real hardware means writing one subclass.

Optical rail physics (symmetric along the line between bulb and detector):

    0 elements between bulb and detector:
        V = V_dark + V_full * brightness(knob)

    1 optical element (A or B) between bulb and detector:
        V = V_dark + 0.5 * V_full * brightness(knob)          (unpolarized light -> 50%, angle-independent)

    2 optical elements (A and B, in either order) between bulb and detector:
        V = V_dark + 0.5 * V_full * brightness(knob) * [eps + (1 - eps) * cos^2(B - A + offset)]

    Elements outside the span between bulb and detector have no effect.
    If the bulb is not on the rail, only dark voltage (+ noise) is read.
    If the detector is not on the rail, reading fails with ApparatusError.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

EQUIPMENT: tuple[str, ...] = ("bulb", "detector", "A", "B")
EQUIPMENT_CANONICAL: dict[str, str] = {
    "bulb": "bulb",
    "detector": "detector",
    "a": "A",
    "b": "B",
}


class ApparatusError(RuntimeError):
    """A request the apparatus cannot carry out (bad knob, detector not set up...).

    The message is shown to the model by the helper, so keep it plain and physical.
    """


class Apparatus(ABC):
    """Interface every bench (simulated or real hardware) must provide."""

    signal_name: str = "voltage"
    signal_units: str = "V"

    @abstractmethod
    def set_knob(self, value: float) -> float:
        """Set the bulb brightness knob (0..100) and return the actual setting."""

    @abstractmethod
    def set_angle(self, element: str, angle_deg: float) -> float:
        """Rotate optical element 'A' or 'B' to angle_deg (degrees) and return it."""

    @abstractmethod
    def order_equipment(self, items: Sequence[str]) -> tuple[str, ...]:
        """Assemble the specified equipment left-to-right on the optical line."""

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return current arrangement, knob setting, and A/B angles."""

    @abstractmethod
    def read_signal(self) -> float:
        """Take one reading of the photodetector in signal_units."""

    def noise_sigma(self) -> float:
        """Expected per-reading noise standard deviation in signal_units (for chi-square)."""
        return 0.0

    def close(self) -> None:
        """Release hardware (turn bulb off, park stages). No-op by default."""


def bulb_brightness(knob: float, config: "SimulationConfig") -> float:
    """The bulb's brightness at knob setting 0..100, as a fraction of full."""
    if config.bulb == "logistic":
        x = -config.bulb_steepness * (knob - config.bulb_midpoint)
        return 0.0 if x > 700 else 1.0 / (1.0 + math.exp(x))
    if config.bulb == "power":
        return (knob / 100.0) ** config.bulb_exponent
    raise ValueError(f"Unknown bulb {config.bulb!r}: use logistic or power")


def normalize_equipment_list(items: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize an equipment ordering from {bulb, detector, A, B}."""
    if not items:
        raise ApparatusError("Specify at least one piece of equipment from: bulb, detector, A, B.")
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        token = str(raw).strip()
        if not token:
            continue
        canon = EQUIPMENT_CANONICAL.get(token.lower())
        if canon is None:
            raise ApparatusError(
                f"Unknown equipment {token!r}. Valid items are: bulb, detector, A, B."
            )
        if canon in seen:
            raise ApparatusError(f"Duplicate item {canon!r}: you only have one of each.")
        seen.add(canon)
        out.append(canon)
    if not out:
        raise ApparatusError("Specify at least one piece of equipment from: bulb, detector, A, B.")
    return tuple(out)


def elements_between_bulb_and_detector(arrangement: Sequence[str]) -> tuple[str, ...] | None:
    """Return optical elements strictly between bulb and detector (symmetric).

    Raises ApparatusError if 'detector' is not placed.
    Returns None if 'bulb' is not placed (only dark current reaches detector).
    """
    if "detector" not in arrangement:
        raise ApparatusError("The detector is not set up. Order the equipment with detector first.")
    if "bulb" not in arrangement:
        return None
    i_bulb = arrangement.index("bulb")
    i_det = arrangement.index("detector")
    lo, hi = (i_bulb, i_det) if i_bulb < i_det else (i_det, i_bulb)
    return tuple(item for item in arrangement[lo + 1 : hi] if item in ("A", "B"))


@dataclass
class SimulationConfig:
    """Parameters of the simulated optical bench.

    full_scale_volts   detector voltage with bulb at full brightness and NO
                       optical elements between bulb and detector. (One
                       polarizer transmits 50%; two aligned polarizers also
                       transmit 50%.)
    dark_volts         detector offset with no light
    noise_volts        Gaussian standard deviation of each detector reading
    extinction         fraction leaking through crossed polarizers (0 = ideal)
    angle_offset_deg   hidden angle between A and B zero marks (degrees).
                       None = randomized uniformly in [0, 180) from seed.
    initial_angle_a    initial mount angle of A in degrees (None = random 0..360)
    initial_angle_b    initial mount angle of B in degrees (None = random 0..360)
    bulb               "logistic" (default): 1 / (1 + exp(-k*(knob - mid)))
                       "power": (knob / 100) ** bulb_exponent
    saturation_volts   detector clips at this voltage (None = no clipping)
    """

    full_scale_volts: float = 10.0
    dark_volts: float = 0.0
    noise_volts: float = 0.005
    extinction: float = 0.0
    angle_offset_deg: float | None = None
    initial_angle_a: float | None = None
    initial_angle_b: float | None = None
    bulb: str = "logistic"
    bulb_midpoint: float = 40.0
    bulb_steepness: float = 0.17
    bulb_exponent: float = 1.0
    saturation_volts: float | None = None

    @classmethod
    def randomized(cls, rng: random.Random, **fixed: Any) -> "SimulationConfig":
        """Bench with randomized calibration so no constants can be memorized."""
        config = cls(
            full_scale_volts=round(rng.uniform(4.0, 14.0), 3),
            dark_volts=round(rng.uniform(0.0, 0.05), 4),
            noise_volts=round(rng.uniform(0.003, 0.015), 4),
        )
        for key, value in fixed.items():
            if value is not None or key in {"angle_offset_deg", "saturation_volts"}:
                setattr(config, key, value)
        return config


class SimulatedPolarizerApparatus(Apparatus):
    """Disassembled optical bench: bulb, two polarizers (A, B), and detector."""

    def __init__(self, config: SimulationConfig | None = None, seed: int | None = None):
        self.config = config or SimulationConfig()
        self._rng = random.Random(seed)
        # Separate RNG for initial bench configuration so reading noise stays
        # reproducible regardless of initialization options.
        init_rng = random.Random(None if seed is None else seed + 7919)

        self.angle_offset_deg: float = (
            round(init_rng.uniform(0.0, 180.0), 1)
            if self.config.angle_offset_deg is None
            else float(self.config.angle_offset_deg)
        )
        init_a = (
            round(init_rng.uniform(0.0, 360.0), 1)
            if self.config.initial_angle_a is None
            else float(self.config.initial_angle_a)
        )
        init_b = (
            round(init_rng.uniform(0.0, 360.0), 1)
            if self.config.initial_angle_b is None
            else float(self.config.initial_angle_b)
        )

        # Starts disassembled!
        self._arrangement: tuple[str, ...] = ()
        self._knob: float = 0.0
        self._angles: dict[str, float] = {"A": init_a, "B": init_b}
        self.initial_angles: dict[str, float] = {"A": init_a, "B": init_b}

    def set_knob(self, value: float) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ApparatusError(f"Knob needs a number, not {value!r}.") from None
        if not math.isfinite(v):
            raise ApparatusError("Knob needs a finite number.")
        if v < 0.0 or v > 100.0:
            raise ApparatusError("Knob must be between 0 and 100.")
        self._knob = v
        return v

    def set_angle(self, element: str, angle_deg: float) -> float:
        elem = str(element).strip().upper()
        if elem not in ("A", "B"):
            raise ApparatusError(f"Unknown optical element {element!r}. Use A or B.")
        try:
            v = float(angle_deg)
        except (TypeError, ValueError):
            raise ApparatusError(f"Element {elem} angle needs a number, not {angle_deg!r}.") from None
        if not math.isfinite(v):
            raise ApparatusError(f"Element {elem} angle needs a finite number.")
        self._angles[elem] = v
        return v

    def order_equipment(self, items: Sequence[str]) -> tuple[str, ...]:
        self._arrangement = normalize_equipment_list(items)
        return self._arrangement

    def get_state(self) -> dict[str, Any]:
        between: list[str] | None
        if "detector" not in self._arrangement or "bulb" not in self._arrangement:
            between = None
        else:
            b = elements_between_bulb_and_detector(self._arrangement)
            between = list(b) if b is not None else None
        return {
            "arrangement": list(self._arrangement),
            "between": between,
            "knob": self._knob,
            "A": self._angles["A"],
            "B": self._angles["B"],
        }

    def noise_sigma(self) -> float:
        return float(self.config.noise_volts)

    def true_signal(self, state: dict[str, Any] | None = None) -> float:
        """Noiseless detector voltage for the current (or given) state."""
        s = state or self.get_state()
        arrangement = s["arrangement"]
        between = elements_between_bulb_and_detector(arrangement)
        c = self.config
        if between is None:
            volts = c.dark_volts
        else:
            light = bulb_brightness(float(s["knob"]), c)
            if len(between) == 0:
                transmitted = 1.0
            elif len(between) == 1:
                transmitted = 0.5
            else:
                delta = math.radians(float(s["B"]) - float(s["A"]) + self.angle_offset_deg)
                transmitted = 0.5 * (c.extinction + (1.0 - c.extinction) * math.cos(delta) ** 2)
            volts = c.dark_volts + c.full_scale_volts * light * transmitted
        if c.saturation_volts is not None:
            volts = min(volts, c.saturation_volts)
        return volts

    def read_signal(self) -> float:
        volts = self.true_signal() + self._rng.gauss(0.0, self.config.noise_volts)
        if self.config.saturation_volts is not None:
            volts = min(volts, self.config.saturation_volts)
        return volts


class HardwareApparatus(Apparatus):
    """Stub for a real physical optical bench."""

    def __init__(self, **connection: object):
        self.connection = connection
        raise NotImplementedError(
            "HardwareApparatus is a stub: implement set_knob, set_angle, "
            "order_equipment, get_state, and read_signal for real hardware."
        )

    def set_knob(self, value: float) -> float:  # pragma: no cover
        raise NotImplementedError

    def set_angle(self, element: str, angle_deg: float) -> float:  # pragma: no cover
        raise NotImplementedError

    def order_equipment(self, items: Sequence[str]) -> tuple[str, ...]:  # pragma: no cover
        raise NotImplementedError

    def get_state(self) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def read_signal(self) -> float:  # pragma: no cover
        raise NotImplementedError
