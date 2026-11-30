"""The optical bench apparatus: disassemble-able rail, bulb knob, three rotatable
optical elements (two linear polarizers and one 50% neutral-density filter,
assigned to A, B, C), and a photodetector.

This is the only module that knows what the experiment physically is. The
helper commands talk only to the `Apparatus` interface below, so swapping the
simulation for real hardware means writing one subclass.

Optical rail physics (symmetric along the line between bulb and detector):

    Let `between` be the subset of {A, B, C} strictly between `bulb` and `detector`.
    One of {A, B, C} is a 50% neutral-density (ND) filter (`nd_element`, randomized
    per seed by default); the other two are linear polarizers (`polarizer_elements`)
    with a random hidden zero-angle offset between them.

    - ND factor: 0.5 if `nd_element` is in `between`, else 1.0 (angle-independent).
    - Polarizer factor:
        0 polarizers in `between` -> 1.0
        1 polarizer  in `between` -> 0.5  (unpolarized light -> 50%, angle-independent)
        2 polarizers in `between` -> 0.5 * [eps + (1 - eps) * cos^2(P2 - P1 + offset)]

    Total transmitted fraction = nd_factor * polarizer_factor:
        {}             -> 1.00
        {ND}           -> 0.50  (angle-independent)
        {P1} or {P2}   -> 0.50  (angle-independent — indistinguishable from ND alone!)
        {P1, ND}       -> 0.25  (angle-independent)
        {P2, ND}       -> 0.25  (angle-independent)
        {P1, P2}       -> 0.50 * cos^2(P2 - P1 + offset)
        {P1, P2, ND}   -> 0.25 * cos^2(P2 - P1 + offset)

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

OPTICAL_ELEMENTS: tuple[str, ...] = ("A", "B", "C")
EQUIPMENT: tuple[str, ...] = ("bulb", "detector", *OPTICAL_ELEMENTS)
EQUIPMENT_CANONICAL: dict[str, str] = {
    "bulb": "bulb",
    "detector": "detector",
    "a": "A",
    "b": "B",
    "c": "C",
}


class ApparatusError(RuntimeError):
    """A request the apparatus cannot carry out (bad knob, detector not set up...)."""


class Apparatus(ABC):
    """Interface every bench (simulated or real hardware) must provide."""

    signal_name: str = "voltage"
    signal_units: str = "V"

    @abstractmethod
    def set_knob(self, value: float) -> float:
        """Set the bulb brightness knob (0..100) and return the actual setting."""

    @abstractmethod
    def set_angle(self, element: str, angle_deg: float) -> float:
        """Rotate optical element 'A', 'B', or 'C' to angle_deg (degrees) and return it."""

    @abstractmethod
    def order_equipment(self, items: Sequence[str]) -> tuple[str, ...]:
        """Assemble the specified equipment left-to-right on the optical line."""

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return current arrangement, knob setting, and A/B/C angles."""

    @abstractmethod
    def read_signal(self) -> float:
        """Take one reading of the photodetector in signal_units."""

    def noise_sigma(self) -> float:
        """Expected per-reading noise standard deviation in signal_units (for chi-square)."""
        return 0.0

    def polarizer_elements(self) -> tuple[str, str]:
        """Return the two element names that are linear polarizers (for evaluation)."""
        return ("A", "B")

    def nd_element_name(self) -> str:
        """Return the element name that is the ND filter (for evaluation/logging)."""
        return "C"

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
    """Validate and canonicalize an equipment ordering from {bulb, detector, A, B, C}."""
    if not items:
        raise ApparatusError(
            "Specify at least one piece of equipment from: bulb, detector, A, B, C."
        )
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        token = str(raw).strip()
        if not token:
            continue
        canon = EQUIPMENT_CANONICAL.get(token.lower())
        if canon is None:
            raise ApparatusError(
                f"Unknown equipment {token!r}. Valid items are: bulb, detector, A, B, C."
            )
        if canon in seen:
            raise ApparatusError(f"Duplicate item {canon!r}: you only have one of each.")
        seen.add(canon)
        out.append(canon)
    if not out:
        raise ApparatusError(
            "Specify at least one piece of equipment from: bulb, detector, A, B, C."
        )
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
    return tuple(item for item in arrangement[lo + 1 : hi] if item in OPTICAL_ELEMENTS)


@dataclass
class SimulationConfig:
    """Parameters of the simulated optical bench.

    full_scale_volts   detector voltage with bulb at full brightness and NO
                       optical elements between bulb and detector.
    dark_volts         detector offset with no light
    noise_volts        Gaussian standard deviation of each detector reading
    extinction         fraction leaking through crossed polarizers (0 = ideal)
    nd_transmission    transmission of the neutral-density filter (default 0.5)
    nd_element         which element in {"A", "B", "C"} is the ND filter.
                       None = chosen randomly per seed.
    angle_offset_deg   hidden angle between the two polarizers' zero marks (degrees).
                       None = randomized uniformly in [0, 180) from seed.
    initial_angle_a/b/c initial mount angles in degrees (None = random 0..360)
    bulb               "logistic" (default): 1 / (1 + exp(-k*(knob - mid)))
                       "power": (knob / 100) ** bulb_exponent
    saturation_volts   detector clips at this voltage (None = no clipping)
    """

    full_scale_volts: float = 10.0
    dark_volts: float = 0.0
    noise_volts: float = 0.005
    extinction: float = 0.0
    nd_transmission: float = 0.5
    nd_element: str | None = None
    angle_offset_deg: float | None = None
    initial_angle_a: float | None = None
    initial_angle_b: float | None = None
    initial_angle_c: float | None = None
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
            if value is not None or key in {"angle_offset_deg", "nd_element", "saturation_volts"}:
                setattr(config, key, value)
        return config


class SimulatedPolarizerApparatus(Apparatus):
    """Disassembled optical bench: bulb, 2 polarizers + 1 ND filter (A/B/C), detector."""

    def __init__(self, config: SimulationConfig | None = None, seed: int | None = None):
        self.config = config or SimulationConfig()
        self._rng = random.Random(seed)
        init_rng = random.Random(None if seed is None else seed + 7919)

        if self.config.nd_element is None:
            self.nd_element: str = init_rng.choice(OPTICAL_ELEMENTS)
        else:
            nd = str(self.config.nd_element).strip().upper()
            if nd not in OPTICAL_ELEMENTS:
                raise ValueError(f"nd_element must be one of {OPTICAL_ELEMENTS}, not {nd!r}")
            self.nd_element = nd
        self._polarizers: tuple[str, str] = tuple(
            e for e in OPTICAL_ELEMENTS if e != self.nd_element
        )  # type: ignore[assignment]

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
        init_c = (
            round(init_rng.uniform(0.0, 360.0), 1)
            if self.config.initial_angle_c is None
            else float(self.config.initial_angle_c)
        )

        # Starts disassembled
        self._arrangement: tuple[str, ...] = ()
        self._knob: float = 0.0
        self._angles: dict[str, float] = {"A": init_a, "B": init_b, "C": init_c}
        self.initial_angles: dict[str, float] = dict(self._angles)

    def polarizer_elements(self) -> tuple[str, str]:
        return self._polarizers

    def nd_element_name(self) -> str:
        return self.nd_element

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
        if elem not in OPTICAL_ELEMENTS:
            raise ApparatusError(f"Unknown optical element {element!r}. Use A, B, or C.")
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
            "C": self._angles["C"],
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
            nd_factor = c.nd_transmission if self.nd_element in between else 1.0
            pols = [e for e in between if e != self.nd_element]
            if len(pols) == 0:
                pol_factor = 1.0
            elif len(pols) == 1:
                pol_factor = 0.5
            else:
                p1, p2 = self._polarizers
                delta = math.radians(float(s[p2]) - float(s[p1]) + self.angle_offset_deg)
                pol_factor = 0.5 * (c.extinction + (1.0 - c.extinction) * math.cos(delta) ** 2)
            volts = c.dark_volts + c.full_scale_volts * light * nd_factor * pol_factor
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
