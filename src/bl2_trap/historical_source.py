"""Audit and index the original Historical Pro procedure source.

The functions in this module do not execute Historical code.  They preserve provenance,
extract the source structure, and identify implementation choices that must be
handled explicitly by the Python conversion.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

_FUNCTION_RE = re.compile(
    r"^\s*(?P<prefix>(?:Static\s+)?Function(?:/[A-Za-z]+)?|Macro|Window)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\((?P<args>[^)]*)\))?",
    re.IGNORECASE,
)
_CONSTANT_DECL_RE = re.compile(
    r"^\s*(?:Static\s+)?(?P<kind>strconstant|Constant)\s+(?P<body>.+?)(?://.*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class HistoricalFunction:
    name: str
    start_line: int
    end_line: int
    arguments: tuple[str, ...]
    declaration: str

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass(frozen=True, slots=True)
class SourceFinding:
    severity: str
    code: str
    line: int
    summary: str
    impact: str
    python_treatment: str


@dataclass(frozen=True, slots=True)
class HistoricalSourceAudit:
    path: str
    sha256: str
    line_count: int
    character_count: int
    historical_version: str | None
    text_encoding: str | None
    function_count: int
    functions: tuple[HistoricalFunction, ...]
    constants: dict[str, str]
    sections: dict[str, tuple[int, int]]
    findings: tuple[SourceFinding, ...]

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["functions"] = [asdict(item) for item in self.functions]
        result["findings"] = [asdict(item) for item in self.findings]
        return result


def _split_arguments(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _split_constant_items(body: str) -> tuple[str, ...]:
    """Split an Historical constant declaration on commas outside quoted strings."""
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for character in body:
        if escaped:
            current.append(character)
            escaped = False
            continue
        if character == "\\":
            current.append(character)
            escaped = True
            continue
        if quote is not None:
            current.append(character)
            if character == quote:
                quote = None
            continue
        if character in {'"', "'"}:
            quote = character
            current.append(character)
            continue
        if character == ",":
            item = "".join(current).strip()
            if item:
                items.append(item)
            current.clear()
            continue
        current.append(character)
    item = "".join(current).strip()
    if item:
        items.append(item)
    return tuple(items)


def extract_functions(text: str) -> tuple[HistoricalFunction, ...]:
    """Return top-level Historical function declarations and source ranges."""
    lines = text.splitlines()
    starts: list[tuple[int, re.Match[str]]] = []
    for number, line in enumerate(lines, start=1):
        match = _FUNCTION_RE.match(line)
        if match:
            starts.append((number, match))
    functions: list[HistoricalFunction] = []
    for index, (start, match) in enumerate(starts):
        next_start = starts[index + 1][0] if index + 1 < len(starts) else len(lines) + 1
        end = next_start - 1
        # Prefer the final End before the next declaration, while retaining comments
        # associated with the function up to the next function declaration.
        for candidate in range(next_start - 1, start, -1):
            if lines[candidate - 1].strip().lower() in {"end", "endmacro"}:
                end = candidate
                break
        declaration = lines[start - 1].strip()
        functions.append(
            HistoricalFunction(
                name=match.group("name"),
                start_line=start,
                end_line=end,
                arguments=_split_arguments(match.group("args")),
                declaration=declaration,
            )
        )
    return tuple(functions)


def extract_constants(text: str) -> dict[str, str]:
    """Extract numeric and string constants, including comma-separated declarations."""
    constants: dict[str, str] = {}
    for line in text.splitlines():
        match = _CONSTANT_DECL_RE.match(line)
        if not match:
            continue
        for item in _split_constant_items(match.group("body")):
            if "=" not in item:
                continue
            name, value = item.split("=", 1)
            name = name.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                constants[name] = value.strip()
    return constants


def _line_of(lines: list[str], pattern: str, *, regex: bool = False) -> int:
    compiled = re.compile(pattern, re.IGNORECASE) if regex else None
    for number, line in enumerate(lines, start=1):
        if compiled.search(line) if compiled else pattern.lower() in line.lower():
            return number
    return 0


def _findings(lines: list[str]) -> tuple[SourceFinding, ...]:
    findings: list[SourceFinding] = []

    def add(
        severity: str,
        code: str,
        pattern: str,
        summary: str,
        impact: str,
        python_treatment: str,
        *,
        regex: bool = False,
    ) -> None:
        line = _line_of(lines, pattern, regex=regex)
        if line:
            findings.append(SourceFinding(severity, code, line, summary, impact, python_treatment))

    add(
        "critical",
        "ACTIVE_DIVERGENCE_OVERRIDE",
        r"^\s*gbeamDivrgncAngle\s*=\s*0\.120",
        "The simulation body overwrites the dashboard divergence angle with 0.120 immediately before radius scaling.",
        "The user-selected value and the earlier R1/R2/LL calculation are ignored for realistic-beam runs in this source snapshot.",
        "The validated Python mode uses the thesis value derived from 3.31 mm, 6.93 mm, and 1700 mm. A source-exact compatibility function preserves the 0.120 behavior only for forensic comparison.",
        regex=True,
    )
    add(
        "high",
        "DIVERGENCE_UNIT_MIX",
        r"r_f=\(1\+\(\(0\.4\*100-ZcoordntOfBirthPlace\[i\]\*100\)/R1\)",
        "The active radius formula multiplies z in metres by 100 while R1 is entered as 3.27, producing an undocumented unit convention.",
        "The expression is not dimensionally transparent and differs from Eq. 5.16 in the dissertation.",
        "The scientific default implements Eq. 5.16 in consistent millimetres; the exact expression remains available in the Historical compatibility audit.",
        regex=True,
    )
    add(
        "high",
        "BEAM_RADIUS_SCALE_0P1_MM",
        "Make/O/N=(numpnts(Intensity)) radiusWave=0+p*0.0001",
        "The source assigns 0.1 mm per radial bin after loading an image scaled at 0.2 mm per pixel.",
        "The radial coordinate is compressed by a factor of two unless an undocumented half-pixel convention was intended.",
        "Python exposes both source-exact 0.1 mm/bin and image-calibrated 0.2 mm/bin conventions and labels them explicitly.",
    )
    add(
        "medium",
        "MAX_PIXEL_NOT_GAUSSIAN_CENTROID",
        "ImageStats procssdBeamImageWv",
        "The radial profile center is the maximum-intensity pixel from ImageStats.",
        "This differs from the dissertation narrative describing a 2-D Gaussian centroid and can be sensitive to pixel noise or scratches.",
        "Python provides source-max-pixel, weighted-centroid, and robust Gaussian-centroid methods; the selected method is recorded in metadata.",
    )
    add(
        "medium",
        "ATAN_RATIO_GUIDING_CENTER",
        "atan(V0_y[i]/V0_x[i])",
        "The initial guiding-center angle uses atan(vy/vx), not a quadrant-aware atan2.",
        "For vx < 0 the displacement can be placed in the wrong quadrant.",
        "The source-exact initialization retains atan(vy/vx); the validated thesis mode uses atan2 and the vector sensitivity mode uses m(v×B)/(qB²).",
    )
    add(
        "low",
        "RECOIL_GRID_RECURSIVE_UNIT_MIX",
        "T=(T+i*dT)*1e-6",
        "The recoil-grid loop adds the previous MeV-valued T to i*dT expressed numerically in eV before multiplying by 1e-6.",
        "The grid remains extremely close to 0.001 eV spacing, but it is not mathematically identical to T=i*dT.",
        "Python reproduces the recursive source grid in `historical_source_energy_grid_ev`; the scientific default uses an explicit endpoint grid.",
    )
    add(
        "medium",
        "RELATIVISTIC_SPEED_CLASSICAL_ENERGY",
        "V0 = c*Sqrt",
        "The source converts sampled recoil energy to speed relativistically and then recomputes component energies with classical ½mv².",
        "The inconsistency is tiny below 752 eV but prevents exact equality between sampled and reconstructed kinetic energy.",
        "Python supports the documented nonrelativistic model for scientific runs and records a source-compatible relativistic-speed option for comparison.",
    )
    add(
        "medium",
        "POTENTIAL_GRID_600_MM",
        "Variable/G gmaxLength= 600",
        "The source potential table spans 0–600 mm with its center at index 301.",
        "This differs from the 0–400 mm magnetic-field domain and requires an explicit z offset before interpolation.",
        "Python evaluates potential directly in global magnet coordinates; the source grid/offset convention is tested separately.",
    )
    add(
        "medium",
        "FIXED_BERTRAM_UPPER_LIMIT",
        "Integrate1d(userfunc, 1e-23, 1485, 0)",
        "Bertram's nominal infinite integral is truncated at k = 1485 m⁻¹.",
        "Accuracy depends on radius and axial position, and no convergence tolerance scan is embedded in the procedure.",
        "Python exposes and regression-tests direct Bertram quadrature convergence.",
    )
    add(
        "low",
        "UNDEFINED_DISABLED_TOTAL_ELECTRODE_CALLBACK",
        "proc=SetVarProcTotlElctrdNum",
        "The panel references a SetVarProcTotlElctrdNum callback that is not defined in the supplied procedure.",
        "The associated total-electrode control is disabled, so the missing callback does not affect the active simulation unless that control is later enabled.",
        "Python provides validated Mark II/Mark III presets plus an editable typed custom geometry, so total electrode count can change without an Historical callback.",
    )
    add(
        "low",
        "SOURCE_MARK_II_CONSTANTS",
        "static Constant klengthOfEachElectrd=0.0186",
        "The procedure header fixes Mark II geometry (16 electrodes, 18.6 mm length, 3.0 mm separation, 13 mm radius).",
        "The supplied source snapshot is not a generic Mark II/Mark III geometry engine despite adjustable dashboard labels.",
        "Python keeps separate Mark II/Mark III presets, identifies this IPF as the Mark II reference implementation, and permits explicitly editable custom geometry without mutating the reference presets.",
    )
    add(
        "low",
        "FIXED_TRAPPED_COUNT_EXTERNAL",
        "Variable numOfPrtns2beSimltd=gnumOfProtonsTobeSimltd",
        "The interactive procedure runs a fixed number of simulated protons, while the dissertation production tables used a fixed trapped-proton target.",
        "A direct dashboard run is not identical to the production stopping rule unless wrapped externally.",
        "Python includes both fixed-vertex and exact fixed-trapped-count orchestration.",
    )
    add(
        "medium",
        "SEED_CHECKBOX_STATE_MISMATCH",
        "CheckBox check2,value=0,side=gUseSameRndmSeed",
        "The panel displays the same-seed checkbox as unchecked while `gUseSameRndmSeed` was initialized to 1 immediately beforehand.",
        "Until the user clicks the checkbox, the visible checkbox state and the global variable used by the simulation can disagree.",
        "Python binds the visible seed controls directly to the runtime settings and exports the effective seed policy with every run.",
    )
    add(
        "medium",
        "DISABLED_GEOMETRY_CALLBACKS_NOOP",
        "Function SetVarProcLengthOfEachElctrd",
        "The callbacks for electrode length, separation, and radius read `dval` but do not assign it to the static geometry constants.",
        "Those controls are disabled in the supplied panel; simply enabling them would make the GUI appear editable without changing the calculation.",
        "Python treats geometry as typed runtime data. Editing length, gap, radius, total electrodes, or per-element measured dimensions changes the actual geometry consumed by potential and trajectory calculations.",
    )
    add(
        "low",
        "CALCULATE_B_BUTTON_IS_STUB",
        "Right now, we are not calculating the field",
        "The `Calculate B Data` handler is a status-message stub rather than a Biot–Savart field solver.",
        "The active Historical workflow loads precomputed seven-column BL2 field files and reshapes/interpolates them.",
        "Python labels this honestly: it loads/audits calculated field data, supports uniform-field studies, and traces field lines; it does not falsely claim the supplied IPF contains a coil-field solver.",
    )
    return tuple(findings)


def audit_historical_source(path: str | Path) -> HistoricalSourceAudit:
    source = Path(path)
    raw = source.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    functions = extract_functions(text)
    constants = extract_constants(text)
    version_match = re.search(r"#pragma\s+HistoricalVersion\s*=\s*([^\s]+)", text, re.IGNORECASE)
    encoding_match = re.search(r"#pragma\s+TextEncoding\s*=\s*\"([^\"]+)\"", text, re.IGNORECASE)

    function_map = {item.name: item for item in functions}
    sections: dict[str, tuple[int, int]] = {}
    for label, first, last in (
        ("dashboard_and_potential", "SimulateTrapNonLinearity", "unhideGizmos"),
        ("magnetic_field", "ReadAllB_Files_1", "dydz"),
        ("beam_model", "ButtonProcLoadBmImg", "addTheBeamCirculrDisGraphToPanl"),
        ("recoil_model", "CalculProtonEnergySpectrum_dwdT", "CalculProtonEnergySpectrum_dwdT"),
        ("monte_carlo", "ProtonTrapSimulByTransportingGC", "RejMethdForNeutronRadialDist"),
        ("visualization_and_results", "SeprtTrppdPrtnsFrmUntrppdOnes", "polynomialFun"),
    ):
        if first in function_map and last in function_map:
            sections[label] = (function_map[first].start_line, function_map[last].end_line)

    return HistoricalSourceAudit(
        path=str(source),
        sha256=sha256(raw).hexdigest(),
        line_count=len(lines),
        character_count=len(text),
        historical_version=version_match.group(1) if version_match else None,
        text_encoding=encoding_match.group(1) if encoding_match else None,
        function_count=len(functions),
        functions=functions,
        constants=constants,
        sections=sections,
        findings=_findings(lines),
    )


def function_markdown(functions: Iterable[HistoricalFunction]) -> str:
    rows = ["| Function | Lines | Arguments |", "|---|---:|---|"]
    for item in functions:
        args = ", ".join(item.arguments) if item.arguments else "—"
        rows.append(f"| `{item.name}` | {item.start_line}–{item.end_line} | `{args}` |")
    return "\n".join(rows) + "\n"
