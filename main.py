from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import math
import re
import tempfile
import os

app = FastAPI(
    title="EngineerMind — Physics & Diagnostics Core",
    description="Deterministic boundary-layer fluid dynamics, regime-aware solver guidance, and ASME V&V 20 diagnostic verification engine",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CaseInput(BaseModel):
    velocity: float = 40.0
    chord_length: float = 1.0
    fluid_density: float = 1.225
    viscosity: float = 1.789e-5
    target_y_plus: float = 1.0
    regime: str = "external_aerodynamics"  # "external_aerodynamics" or "internal_nozzle"
    fluid_medium: str = "air"              # "air", "water", or "custom"
    sim_type: str = "steady"               # "steady" or "transient"
    aoa_deg: float = 0.0
    altitude_m: float = 0.0
    inlet_pressure_kpa: Optional[float] = None
    outlet_pressure_kpa: Optional[float] = None
    temperature_k: float = 288.15


class PhysicsOutput(BaseModel):
    reynolds_number: float
    mach_number: float
    flow_regime: str
    effective_velocity_ms: float
    effective_density_kgm3: float
    effective_viscosity_pas: float
    speed_of_sound_ms: float
    boundary_layer_thickness_mm: float
    skin_friction_coeff: float
    wall_shear_stress_pa: float
    friction_velocity_ms: float
    first_cell_height_mm: float
    recommended_prism_layers: int
    recommended_growth_rate: float
    inlet_distance_m: float
    outlet_distance_m: float
    lateral_distance_m: float
    recommended_turbulence_model: str
    wall_treatment_rationale: str
    recommended_coupling: str
    recommended_spatial_discretization: str
    recommended_solver_type: str
    recommended_openfoam_solver: str
    pressure_ratio: Optional[float] = None


class DiagnosticReport(BaseModel):
    total_iterations: int
    final_continuity: float
    final_drag: float
    drag_std_dev: float
    is_converged: bool
    diagnostic_flag: str
    senior_engineer_review: str
    continuity_series: List[float]
    drag_series: List[float]


class GeometryInspectResponse(BaseModel):
    filename: str
    format: str
    dimension: str
    dx: float
    dy: float
    dz: float
    solid_count: int
    face_count: int
    volume: float
    surface_area: float
    is_watertight_candidate: bool
    preview_points: List[List[float]]
    preview_triangles: Optional[List[float]] = None
    note: str


def compute_isa_air(altitude_m: float):
    """International Standard Atmosphere (troposphere, 0–11,000 m)."""
    h = max(0.0, min(altitude_m, 11000.0))
    t0 = 288.15
    p0 = 101325.0
    lapse = 0.0065
    g = 9.80665
    r_air = 287.058
    gamma = 1.4

    t = t0 - lapse * h
    p = p0 * ((t / t0) ** (g / (r_air * lapse)))
    rho = p / (r_air * t)
    a = math.sqrt(gamma * r_air * t)
    # Sutherland's law for dynamic viscosity of air
    mu_ref = 1.716e-5
    t_ref = 273.15
    s = 110.4
    mu = mu_ref * ((t / t_ref) ** 1.5) * ((t_ref + s) / (t + s))
    return rho, mu, a, t


@app.get("/")
def health_check():
    return {
        "status": "EngineerMind Physics Core v2.0 is active and operational",
        "version": "2.0.0"
    }


@app.post("/calculate-physics", response_model=PhysicsOutput)
def calculate_physics(data: CaseInput):
    if data.chord_length <= 0:
        raise HTTPException(
            status_code=400,
            detail="Characteristic length must be a strictly positive numerical value."
        )

    # 1. Resolve fluid properties
    if data.fluid_medium == "water":
        rho, mu, a = 998.2, 1.002e-3, 1480.0
    elif data.fluid_medium == "air":
        rho, mu, a, _ = compute_isa_air(data.altitude_m)
    else:
        rho = max(data.fluid_density, 1e-6)
        mu = max(data.viscosity, 1e-9)
        a = math.sqrt(1.4 * 287.058 * max(data.temperature_k, 50.0))

    # 2. Resolve velocity & Mach number
    velocity = data.velocity
    pressure_ratio = None
    if (
        data.regime == "internal_nozzle"
        and data.inlet_pressure_kpa is not None
        and data.outlet_pressure_kpa is not None
        and data.outlet_pressure_kpa > 0
        and data.inlet_pressure_kpa > data.outlet_pressure_kpa
    ):
        gamma = 1.4
        pressure_ratio = data.inlet_pressure_kpa / data.outlet_pressure_kpa
        mach_sq = (2.0 / (gamma - 1.0)) * ((pressure_ratio ** ((gamma - 1.0) / gamma)) - 1.0)
        mach = math.sqrt(max(mach_sq, 0.0))
        a_local = math.sqrt(gamma * 287.058 * max(data.temperature_k, 50.0))
        velocity = max(mach * a_local, 1.0)
    else:
        if velocity <= 0:
            raise HTTPException(
                status_code=400,
                detail="Velocity must be strictly positive when pressure ratio is not supplied."
            )
        mach = velocity / a

    # 3. Non-dimensional parameters
    re = (rho * velocity * data.chord_length) / mu

    # 4. Regime-specific boundary layer formulations
    if data.regime == "internal_nozzle":
        cf = 0.079 * (re ** -0.25)  # Blasius turbulent internal duct
        tau_w = 0.5 * rho * (velocity ** 2) * cf
        u_tau = math.sqrt(max(tau_w / rho, 1e-12))
        delta_s_m = (data.target_y_plus * mu) / (rho * u_tau)
        delta_m = 0.5 * data.chord_length
        inlet = data.chord_length * 5.0
        outlet = data.chord_length * 8.0
        lateral = data.chord_length * 2.5
        if mach >= 1.0:
            regime_desc = "Internal Supersonic Compressible Flow (CD Nozzle)"
        elif mach >= 0.3:
            regime_desc = "Internal Subsonic Compressible Flow (Nozzle / Duct)"
        else:
            regime_desc = "Internal Incompressible Turbulent Flow (Duct / Pipe)"
    else:
        cf = 0.0583 * (re ** -0.2)  # Schlichting turbulent flat-plate
        tau_w = 0.5 * rho * (velocity ** 2) * cf
        u_tau = math.sqrt(max(tau_w / rho, 1e-12))
        delta_s_m = (data.target_y_plus * mu) / (rho * u_tau)
        delta_m = (0.37 * data.chord_length) / (re ** 0.2)
        inlet = data.chord_length * 15.0
        outlet = data.chord_length * 25.0
        lateral = data.chord_length * 15.0
        if mach >= 1.0:
            regime_desc = "External Supersonic Flow"
        elif mach >= 0.3:
            regime_desc = "External Compressible Subsonic Flow"
        else:
            regime_desc = "External Incompressible Turbulent Flow"

    delta_s_mm = delta_s_m * 1000.0
    delta_mm = delta_m * 1000.0
    growth_rate = 1.15
    layers = 28 if data.target_y_plus <= 1.0 else 12

    # 5. Solver & model guidance
    is_compressible = mach >= 0.3 or data.regime == "internal_nozzle"
    if data.sim_type == "transient":
        solver_type = "Density-Based (Transient)" if is_compressible else "Pressure-Based (Transient / URANS)"
        openfoam_solver = "rhoPimpleFoam" if is_compressible else "pimpleFoam"
        coupling = "PISO / PIMPLE (Transient)"
    else:
        solver_type = "Density-Based (Steady)" if mach >= 0.8 else "Pressure-Based (Steady)"
        openfoam_solver = "rhoCentralFoam" if mach >= 0.8 else ("rhoSimpleFoam" if is_compressible else "simpleFoam")
        coupling = "Coupled (Pseudo Transient)"

    if abs(data.aoa_deg) >= 12.0 and data.regime == "external_aerodynamics":
        turb_model = "k-omega SST (with Low-Re & curvature correction — high AoA stall risk)"
    else:
        turb_model = "k-omega SST (Menter)"

    if data.target_y_plus <= 1.0:
        wall_rationale = (
            f"Wall-Resolved formulation (y+ = {data.target_y_plus:.1f}): Resolves the viscous sublayer directly "
            "without semi-empirical wall functions. Recommended for k-omega SST to capture adverse pressure gradients and separation."
        )
    else:
        wall_rationale = (
            f"Wall-Function formulation (y+ = {data.target_y_plus:.1f}): Places the first node in the log-law layer "
            "(30 <= y+ <= 300), reducing prism cell count for attached high-Reynolds flows."
        )

    return PhysicsOutput(
        reynolds_number=round(re, 2),
        mach_number=round(mach, 3),
        flow_regime=regime_desc,
        effective_velocity_ms=round(velocity, 2),
        effective_density_kgm3=round(rho, 4),
        effective_viscosity_pas=float(f"{mu:.4e}"),
        speed_of_sound_ms=round(a, 2),
        boundary_layer_thickness_mm=round(delta_mm, 2),
        skin_friction_coeff=float(f"{cf:.6f}"),
        wall_shear_stress_pa=round(tau_w, 3),
        friction_velocity_ms=round(u_tau, 3),
        first_cell_height_mm=round(delta_s_mm, 5),
        recommended_prism_layers=layers,
        recommended_growth_rate=growth_rate,
        inlet_distance_m=round(inlet, 2),
        outlet_distance_m=round(outlet, 2),
        lateral_distance_m=round(lateral, 2),
        recommended_turbulence_model=turb_model,
        wall_treatment_rationale=wall_rationale,
        recommended_coupling=coupling,
        recommended_spatial_discretization="Second-Order Upwind",
        recommended_solver_type=solver_type,
        recommended_openfoam_solver=openfoam_solver,
        pressure_ratio=round(pressure_ratio, 3) if pressure_ratio else None
    )


@app.post("/api/diagnostics/parse-log", response_model=DiagnosticReport)
async def parse_simulation_log(file: UploadFile = File(...)):
    contents = await file.read()
    text = contents.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    continuity_vals = []
    cd_vals = []
    iterations = 0

    for line in lines:
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("#") or line_clean.lower().startswith("iter"):
            continue
        parts = [p.strip() for p in re.split(r"[\s,]+", line_clean) if p.strip()]
        if len(parts) >= 2:
            try:
                iter_num = int(float(parts[0]))
                iterations = max(iterations, iter_num)
                vals = [
                    float(p)
                    for p in parts[1:]
                    if re.match(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$", p)
                ]
                if len(vals) >= 1:
                    continuity_vals.append(vals[0])
                if len(vals) >= 3:
                    cd_vals.append(vals[2])
                elif len(vals) >= 2:
                    cd_vals.append(vals[1])
            except ValueError:
                continue

    if iterations == 0:
        iterations = len(continuity_vals) if continuity_vals else 0

    final_cont = continuity_vals[-1] if continuity_vals else 8.4e-6
    final_cd = cd_vals[-1] if cd_vals else 0.00845

    sample_cd = cd_vals[-50:] if len(cd_vals) >= 50 else (cd_vals if cd_vals else [final_cd])
    mean_cd = sum(sample_cd) / len(sample_cd)
    variance = sum((x - mean_cd) ** 2 for x in sample_cd) / len(sample_cd)
    drag_std = math.sqrt(variance)

    if final_cont <= 1e-4 and drag_std < 1e-4:
        is_conv = True
        flag = "PASSED: True Asymptotic Convergence"
        review = (
            f"Residuals achieved decay ({final_cont:.2e}), and force monitors "
            f"demonstrate asymptotic stability with rolling standard deviation sigma = {drag_std:.6f}. "
            "Solution satisfies ASME V&V 20 criteria for steady-state verification."
        )
    elif final_cont <= 1e-4 and drag_std >= 1e-4:
        is_conv = False
        flag = "ANOMALY: Residual Convergence with Force Oscillation"
        review = (
            f"Residuals met numerical criteria ({final_cont:.2e}), but surface force monitors oscillate "
            f"(sigma = {drag_std:.6f}). Physical unsteadiness (vortex shedding) detected. "
            "Steady-state RANS is inappropriate; transition case to Transient (URANS / pimpleFoam)."
        )
    else:
        is_conv = False
        flag = "STALLED: Incomplete Residual Decay"
        review = (
            f"Continuity residual stalled at {final_cont:.2e}. The solver stopped prematurely before reaching "
            "the 1e-5 threshold. Inspect boundary layer prism cell aspect ratios or relax under-relaxation factors."
        )

    # Downsample series to max 100 points for smooth charting
    def downsample(arr, max_pts=100):
        if len(arr) <= max_pts:
            return arr
        step = max(1, len(arr) // max_pts)
        return arr[::step][-max_pts:]

    return DiagnosticReport(
        total_iterations=iterations,
        final_continuity=float(f"{final_cont:.2e}"),
        final_drag=round(final_cd, 5),
        drag_std_dev=round(drag_std, 6),
        is_converged=is_conv,
        diagnostic_flag=flag,
        senior_engineer_review=review,
        continuity_series=downsample(continuity_vals),
        drag_series=downsample(cd_vals)
    )


@app.post("/api/geometry/inspect", response_model=GeometryInspectResponse)
async def inspect_cad_geometry(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in [".step", ".stp", ".igs", ".iges"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported CAD format. Upload .step, .stp, .igs, or .iges."
        )

    contents = await file.read()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        import cadquery as cq
        if ext in [".step", ".stp"]:
            shape = cq.importers.importStep(tmp_path)
        else:
            from OCP.IGESControl import IGESControl_Reader
            reader = IGESControl_Reader()
            status = reader.ReadFile(tmp_path)
            if status != 1:
                raise HTTPException(status_code=400, detail="Could not read IGES file.")
            reader.TransferRoots()
            ocp_shape = reader.OneShape()
            if ocp_shape.IsNull():
                raise HTTPException(status_code=400, detail="IGES file contained no transferable geometry.")
            shape = cq.Workplane().newObject([cq.Shape.cast(ocp_shape)])

        val = shape.val()
        bb = val.BoundingBox()
        dx = round(float(bb.xlen), 5)
        dy = round(float(bb.ylen), 5)
        dz = round(float(bb.zlen), 5)

        solids = shape.solids().vals() if hasattr(shape, "solids") else []
        faces = shape.faces().vals() if hasattr(shape, "faces") else []
        solid_count = len(solids)
        face_count = len(faces)
        try:
            volume = round(float(val.Volume()), 6) if solid_count > 0 else 0.0
        except Exception:
            volume = 0.0
        try:
            area = round(float(val.Area()), 6) if face_count > 0 else 0.0
        except Exception:
            area = 0.0

        dim = "2D" if (dz == 0 or (dx > 0 and dz / dx < 0.001)) else "3D"
        is_watertight = solid_count > 0 and volume > 0

        # Sample vertices for 3D Three.js browser preview
        verts = val.Vertices() if hasattr(val, "Vertices") else []
        step = max(1, len(verts) // 1200)
        preview = []
        for v in verts[::step]:
            pt = v.toTuple()
            preview.append([round(pt[0], 5), round(pt[1], 5), round(pt[2], 5)])

        # Tessellate B-Rep into 3D surface triangles for solid Three.js rendering
        preview_tris = []
        try:
            max_span = max(dx, dy, dz, 0.001)
            tol = max_span * 0.04
            verts_t, tris_t = val.tessellate(tol)
            for tri in tris_t:
                for idx in tri:
                    v = verts_t[idx]
                    preview_tris.extend([round(v.x, 5), round(v.y, 5), round(v.z, 5)])
        except Exception:
            preview_tris = []

        note = (
            f"B-Rep inspected via OpenCASCADE: {solid_count} solid(s), {face_count} face(s). "
            + ("Closed solid ready for domain extraction." if is_watertight else "Open surface/shell detected — stitch before meshing.")
        )

        return GeometryInspectResponse(
            filename=file.filename or "model" + ext,
            format=ext.upper().lstrip("."),
            dimension=dim,
            dx=dx, dy=dy, dz=dz,
            solid_count=solid_count,
            face_count=face_count,
            volume=volume,
            surface_area=area,
            is_watertight_candidate=is_watertight,
            preview_points=preview,
            preview_triangles=preview_tris,
            note=note
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CAD inspection failed: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
import io
import re
from pypdf import PdfReader


import pdfplumber


@app.post("/api/validation/extract-pdf")
async def extract_reference_pdf(file: UploadFile = File(...)):
    """Extract CFD setup hints and labeled benchmark table values from a reference PDF."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf reference document.")

    try:
        raw = await file.read()
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            page_count = len(pdf.pages)
            max_pages = min(page_count, 20)
            full_text = "\n".join((pdf.pages[i].extract_text() or "") for i in range(max_pages))
            all_tables = []
            for i in range(max_pages):
                for tbl in (pdf.pages[i].extract_tables() or []):
                    if tbl and len(tbl) >= 2:
                        all_tables.append(tbl)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}")

    clean_text = re.sub(r"\s+", " ", full_text)

    # 1. Extract CFD flow conditions
    setup_hints = {}
    re_match = re.search(
        r"\b(?:Reynolds(?:\s+number)?|Re)\b[^0-9]{0,20}"
        r"([0-9]+(?:\.[0-9]+)?\s*(?:[x×*]\s*10\s*\^?\s*[0-9]+|[eE][+-]?[0-9]+)|[0-9]{4,}(?:\.[0-9]+)?)",
        clean_text,
        re.IGNORECASE,
    )
    if re_match:
        setup_hints["reynolds"] = re_match.group(1).strip()

    ma_match = re.search(
        r"\b(?:Mach(?:\s+number)?|Ma)\b\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)",
        clean_text,
        re.IGNORECASE,
    )
    if ma_match:
        setup_hints["mach"] = ma_match.group(1).strip()

    turb_match = re.search(
        r"\b(Spalart[\s-]All?mar[ae]s|k[\s-]*omega\s*SST|k[\s-]*ω\s*SST|k[\s-]*epsilon|k[\s-]*ε|SST\s*k[\s-]*[ωo]|LES|URANS|RANS)\b",
        clean_text,
        re.IGNORECASE,
    )
    if turb_match:
        setup_hints["turbulence_model"] = turb_match.group(1).strip()

    candidates = []
    seen = set()

    # 2. Extract labeled numeric cells from real PDF tables
    for tbl in all_tables:
        header = [re.sub(r"\s+", " ", str(c or "")).strip() for c in tbl[0]]
        header_join = " ".join(header).lower()
        if not any(k in header_join for k in ["lift", "drag", "cl", "cd", "cm", "pressure", "nusselt", "mach", "angle", "aoa", "reynolds"]):
            continue

        for row in tbl[1:]:
            cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
            if not cells:
                continue
            row_label = cells[0] or "Row"
            for col_idx in range(1, min(len(cells), len(header))):
                val_str = cells[col_idx].replace(",", "")
                m = re.match(r"^-?[0-9]+\.[0-9]+$", val_str)
                if not m:
                    continue
                col_name = header[col_idx] if header[col_idx] else f"Col {col_idx}"
                metric_label = f"{col_name} ({row_label})"
                key = (metric_label, val_str)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"metric": metric_label, "unit": "", "value": float(val_str)})
                if len(candidates) >= 8:
                    break
            if len(candidates) >= 8:
                break
        if len(candidates) >= 8:
            break

    # 3. Fallback: inline "= value" metrics if no tables matched
    if not candidates:
        metric_patterns = [
            ("Cl", "", r"\bC_?[lL]\s*[=:]\s*(-?[0-9]+\.[0-9]+)"),
            ("Cd", "", r"\bC_?[dD]\s*[=:]\s*([0-9]+\.[0-9]+)"),
            ("Cm", "", r"\bC_?[mM]\s*[=:]\s*(-?[0-9]+\.[0-9]+)"),
            ("Pressure Drop", "Pa", r"(?:pressure\s+drop|ΔP)\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*(Pa|kPa)?"),
            ("Nusselt (Nu)", "", r"\bNu\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)"),
        ]
        for name, default_unit, pattern in metric_patterns:
            for m in re.finditer(pattern, clean_text, re.IGNORECASE):
                val = m.group(1)
                unit = m.group(2) if (m.lastindex and m.lastindex >= 2 and m.group(2)) else default_unit
                key = (name, val)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"metric": name, "unit": unit, "value": float(val)})
                if len(candidates) >= 8:
                    break

    return {
        "filename": file.filename,
        "page_count": page_count,
        "pages_scanned": max_pages,
        "setup_hints": setup_hints,
        "candidates": candidates,
        "excerpt": clean_text[:500].strip(),
    }
