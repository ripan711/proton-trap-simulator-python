"""Readable, standalone scientific-method article for the application."""

from __future__ import annotations

from html import escape
from typing import Any


def _symbols(st: Any, rows: list[tuple[str, str, str]]) -> None:
    """Render a compact symbol glossary beside an equation."""
    body = "".join(
        "<tr>"
        f"<td class='symbol'>{escape(symbol)}</td>"
        f"<td>{escape(meaning)}</td>"
        f"<td class='units'>{escape(units)}</td>"
        "</tr>"
        for symbol, meaning, units in rows
    )
    st.markdown(
        "<div class='symbol-wrap'><table class='symbol-table'>"
        "<thead><tr><th>Symbol</th><th>Meaning</th><th>Units</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _trap_sketch(st: Any) -> None:
    """Draw a simplified, responsive trap cross-section without external assets."""
    st.markdown(
        r"""
<div class="trap-figure" role="img" aria-label="Segmented cylindrical proton trap">
<svg viewBox="0 0 980 390" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="powered" x1="0" x2="1"><stop offset="0" stop-color="#ffb45c"/><stop offset="1" stop-color="#f36f55"/></linearGradient>
    <linearGradient id="ground" x1="0" x2="1"><stop offset="0" stop-color="#7bcbd0"/><stop offset="1" stop-color="#2f8f9d"/></linearGradient>
    <marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#216b9a"/></marker>
  </defs>
  <rect x="32" y="24" width="916" height="322" rx="22" fill="#f8fbfc" stroke="#d6e2e6"/>
  <text x="490" y="56" text-anchor="middle" class="svg-title">axisymmetric longitudinal section</text>
  <line x1="145" y1="91" x2="830" y2="91" stroke="#216b9a" stroke-width="4" marker-end="url(#arrow)"/>
  <text x="490" y="80" text-anchor="middle" class="svg-label">predominantly axial magnetic field B</text>
  <rect x="98" y="156" width="744" height="96" rx="48" fill="#ffffff" stroke="#a9bbc5" stroke-width="2"/>
  <line x1="85" y1="204" x2="895" y2="204" stroke="#6f8491" stroke-dasharray="8 7"/><text x="900" y="210" class="svg-small">z</text>
  <g stroke="#ffffff" stroke-width="4">
    <rect x="101" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="147" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="193" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="239" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="285" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="331" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/><rect x="377" y="130" width="42" height="148" rx="7" fill="#b9c7cd"/>
    <rect x="423" y="130" width="42" height="148" rx="7" fill="url(#powered)"/><rect x="469" y="130" width="42" height="148" rx="7" fill="url(#powered)"/><rect x="515" y="130" width="42" height="148" rx="7" fill="url(#powered)"/>
    <rect x="561" y="130" width="42" height="148" rx="7" fill="url(#ground)"/><rect x="607" y="130" width="42" height="148" rx="7" fill="url(#ground)"/><rect x="653" y="130" width="42" height="148" rx="7" fill="url(#ground)"/>
    <rect x="699" y="130" width="42" height="148" rx="7" fill="url(#powered)"/><rect x="745" y="130" width="42" height="148" rx="7" fill="url(#powered)"/><rect x="791" y="130" width="42" height="148" rx="7" fill="url(#powered)"/>
  </g>
  <g class="svg-number" text-anchor="middle"><text x="122" y="120">16</text><text x="168" y="120">15</text><text x="214" y="120">14</text><text x="260" y="120">13</text><text x="306" y="120">12</text><text x="352" y="120">11</text><text x="398" y="120">10</text><text x="444" y="120">9</text><text x="490" y="120">8</text><text x="536" y="120">7</text><text x="582" y="120">6</text><text x="628" y="120">5</text><text x="674" y="120">4</text><text x="720" y="120">3</text><text x="766" y="120">2</text><text x="812" y="120">1</text></g>
  <path d="M430 218 C495 181,555 235,620 196 S735 208,792 178" fill="none" stroke="#7d4cc2" stroke-width="4"/><circle cx="625" cy="203" r="8" fill="#f5d547" stroke="#614b00" stroke-width="2"/>
  <text x="625" y="190" class="svg-small">sampled proton birth</text><text x="625" y="238" text-anchor="middle" class="svg-small">guiding-center path</text>
  <line x1="557" y1="302" x2="699" y2="302" stroke="#263f50" stroke-width="2"/><line x1="557" y1="294" x2="557" y2="310" stroke="#263f50" stroke-width="2"/><line x1="699" y1="294" x2="699" y2="310" stroke="#263f50" stroke-width="2"/>
  <text x="628" y="326" text-anchor="middle" class="svg-small">central width 2ℓ</text><text x="490" y="302" text-anchor="middle" class="svg-small">mirror d₂</text><text x="766" y="302" text-anchor="middle" class="svg-small">door d₁</text><text x="260" y="302" text-anchor="middle" class="svg-small">unused segments</text>
  <line x1="628" y1="204" x2="628" y2="150" stroke="#263f50" stroke-width="2"/><text x="636" y="148" class="svg-small">inner radius R</text>
  <rect x="117" y="354" width="18" height="18" rx="4" fill="#f36f55"/><text x="142" y="368" class="svg-small">powered end electrodes (+V₀)</text>
  <rect x="403" y="354" width="18" height="18" rx="4" fill="#2f8f9d"/><text x="428" y="368" class="svg-small">grounded central electrodes (0 V surface)</text>
  <line x1="743" y1="363" x2="775" y2="363" stroke="#7d4cc2" stroke-width="4"/><text x="782" y="368" class="svg-small">transported G.C.</text>
</svg>
<p class="figure-caption"><b>Conceptual Mark II 3-3-3 example, not to scale.</b> All 16 physical segments are shown. Electrodes 1–3 form the door, 4–6 the selected grounded region, 7–9 the mirror, and 10–16 remain outside this active well. A scan moves this membership window while the software computes every physical edge from the selected length and gap table.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_method_article(st: Any, *, version: str) -> None:
    """Render the public method note without simulation-workspace controls."""
    st.markdown(
        """
<style>
[data-testid="stSidebar"], [data-testid="stHeader"] {display:none !important;}
.stApp {background:linear-gradient(180deg,#eef4f5 0,#f8fafb 420px,#f5f7f8 100%);}
.block-container {max-width:1120px; padding:2.4rem 3.2rem 6rem;}
.article-hero {background:linear-gradient(135deg,#0b3648,#0d6f78 68%,#11909a); color:white; border-radius:26px; padding:3rem 3.3rem; box-shadow:0 22px 65px rgba(13,49,65,.20);}
.article-kicker {color:#9ce9e4; font-weight:800; letter-spacing:.1em; text-transform:uppercase; font-size:.78rem;}
.article-hero h1 {color:white; font-size:clamp(2.2rem,5vw,3.55rem); line-height:1.04; margin:.45rem 0 .9rem; max-width:900px;}
.article-hero p {color:#d9f1f1; font-size:1.18rem; line-height:1.68; max-width:890px; margin:0;}
.article-note {border-left:5px solid #13a3a5; background:#eaf7f6; padding:1rem 1.2rem; border-radius:0 12px 12px 0; margin:1.2rem 0 1.7rem; color:#1c4455; line-height:1.62;}
.article-warning {border-left-color:#d77a27; background:#fff4e8;}
h2 {margin-top:2.8rem !important; color:#102a43 !important; font-size:1.75rem !important;}
h3 {margin-top:2rem !important; color:#1a4a5e !important; font-size:1.28rem !important;}
p, li {font-size:1.03rem; line-height:1.72; color:#334e5f;}
[data-testid="stLatex"] {background:white; border:1px solid #dbe6e9; border-radius:14px; padding:1.15rem 1.25rem; margin:.9rem 0 1rem; overflow-x:auto; box-shadow:0 5px 18px rgba(16,42,67,.045);}
[data-testid="stLatex"] .katex, [data-testid="stLatex"] span {font-size:1.10em !important; line-height:1.35 !important;}
.symbol-wrap {overflow-x:auto; margin:.2rem 0 1.5rem;}.symbol-table {width:100%; border-collapse:separate; border-spacing:0; background:white; border:1px solid #dbe6e9; border-radius:12px; overflow:hidden; font-size:.94rem;}
.symbol-table th {background:#e9f3f4; color:#164656; text-align:left; padding:.65rem .8rem;}.symbol-table td {padding:.62rem .8rem; border-top:1px solid #e5ecef; color:#3d5665;}.symbol-table .symbol {font-family:Georgia,serif; font-weight:700; color:#0b6c75; white-space:nowrap;}.symbol-table .units {white-space:nowrap; color:#667c88;}
.trap-figure {background:white; border:1px solid #d6e2e6; border-radius:18px; padding:.8rem; box-shadow:0 12px 32px rgba(16,42,67,.07); margin:1.1rem 0 1.6rem; overflow:hidden;}.trap-figure svg {width:100%; height:auto; display:block;}.svg-title {font:700 19px system-ui,sans-serif; fill:#153e52;}.svg-label {font:650 16px system-ui,sans-serif; fill:#216b9a;}.svg-small {font:500 14px system-ui,sans-serif; fill:#334e5f;}.svg-number {font:650 11px system-ui,sans-serif; fill:#385666;}.figure-caption {font-size:.9rem; color:#657b87; margin:.45rem .6rem .3rem;}
.process-grid {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.75rem; margin:1.2rem 0;}.process-card {background:white; border:1px solid #d8e4e7; border-radius:14px; padding:1rem; color:#334e5f; min-height:112px; box-shadow:0 5px 15px rgba(16,42,67,.04);}.process-card b {display:block; color:#087782; margin-bottom:.35rem;}
@media(max-width:780px){.block-container{padding:1rem 1rem 4rem}.article-hero{padding:2rem 1.4rem}.process-grid{grid-template-columns:1fr 1fr}.symbol-table{font-size:.86rem}}
</style>
<div class="article-hero"><div class="article-kicker">Scientific method · model, equations, and validation</div><h1>How the segmented proton-trap simulation works</h1><p>From a cylindrical electrode stack and a three-dimensional magnetic-field map to a sampled neutron-decay proton, a transported guiding center, and a reproducible trapped/untrapped decision.</p></div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("## The complete calculation at a glance")
    st.markdown(
        """
<div class="process-grid">
 <div class="process-card"><b>1 · Build the trap</b>Place every electrode and gap on the magnetic z coordinate; select mirror, center, and door groups.</div>
 <div class="process-card"><b>2 · Solve the fields</b>Evaluate the cylindrical electrostatic boundary-value problem and interpolate the supplied magnetic vector field.</div>
 <div class="process-card"><b>3 · Generate a decay</b>Sample position from the beam model, recoil energy from the Nachtmann density, and an isotropic velocity.</div>
 <div class="process-card"><b>4 · Decide confinement</b>Initialize the guiding center, advance it with equal-time RK4, and require a reflection at both end barriers.</div>
</div>
<div class="article-note"><b>What the model represents.</b> The apparatus is an axisymmetric stack of conducting cylindrical rings in a predominantly axial magnetic field. The end groups are held at a positive voltage and the chosen middle group is grounded. The model averages the rapid cyclotron rotation and follows the center of that orbit. It does not invent a third physical proton outcome: a trajectory that leaves a supplied numerical domain is reported separately as an input/numerical failure.</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("## 1 · Constructing the segmented trap")
    _trap_sketch(st)
    st.markdown(
        "Electrode numbers run from the upstream end toward the downstream end, while the magnetic "
        "coordinate increases in the opposite physical direction. The geometry layer performs that "
        "reversal once. Every run stores the actual electrode IDs in the door, central, and mirror "
        "groups. A length scan fixes the door and moves the mirror downstream as the length increases. A slosh scan shifts both end groups together."
    )
    st.latex(
        r"2\ell=z_{\mathrm{door,in}}-z_{\mathrm{mirror,in}},\qquad "
        r"d_1=z_{\mathrm{door,out}}-z_{\mathrm{door,in}},\qquad "
        r"d_2=z_{\mathrm{mirror,in}}-z_{\mathrm{mirror,out}}"
    )
    _symbols(
        st,
        [
            ("z", "axial coordinate of the magnetic-field grid", "mm"),
            ("2ℓ", "distance between the inner faces of the powered end groups", "mm"),
            ("d₁", "complete axial width of the powered door group", "mm"),
            ("d₂", "complete axial width of the powered mirror group", "mm"),
            ("R", "inner radius of the cylindrical electrode surface", "mm"),
            ("V₀", "voltage applied to each powered end group", "V"),
        ],
    )
    st.markdown(
        "Each width is a sum of the selected electrode lengths and the gaps between them. Nominal "
        "mode uses trap-specific dimensions. Individual-dimension mode uses every published or "
        "user-entered value directly; it never replaces them with a mean."
    )

    st.markdown("## 2 · Electrostatic potential inside the cylindrical bore")
    st.markdown(
        "The vacuum bore contains no prescribed volume charge, so its potential is the unique "
        "solution of Laplace’s equation with the electrode voltages as boundary conditions. "
        "Axisymmetry removes any dependence on azimuth."
    )
    st.latex(
        r"\frac{\partial^2\Phi}{\partial r^2}+\frac{1}{r}\frac{\partial\Phi}{\partial r}"
        r"+\frac{\partial^2\Phi}{\partial z^2}=0"
    )
    _symbols(
        st,
        [
            ("Φ(r,z)", "electrostatic potential in the vacuum bore", "V"),
            ("r=√(x²+y²)", "radial distance from the trap axis", "mm"),
            ("z", "local axial coordinate, zero at the selected well center", "mm"),
        ],
    )
    st.markdown(
        "Separation of variables produces the regular radial solution I₀(kr). The singular "
        "modified-Bessel solution is excluded because it diverges on the axis. SciPy supplies the "
        "zeroth-order modified Bessel function used by the solver; its defining series is"
    )
    st.latex(r"I_0(u)=\sum_{j=0}^{\infty}\frac{(u/2)^{2j}}{(j!)^2}")
    st.markdown(
        "The response to an axial voltage step on a cylindrical wall is Bertram’s function:"
    )
    st.latex(
        r"\mathcal B(r,z)=\frac{2}{\pi}\int_0^\infty"
        r"\frac{I_0(kr)}{I_0(kR)}\frac{\sin(kz)}{k}\,dk"
    )
    _symbols(
        st,
        [
            ("𝓑(r,z)", "dimensionless cylindrical step response", "1"),
            ("I₀", "zeroth-order modified Bessel function of the first kind", "1"),
            ("k", "separation/integration wave number", "mm⁻¹"),
            ("R", "electrode inner radius", "mm"),
        ],
    )
    st.markdown(
        "A finite powered band is the difference between two wall steps. Adding the positive-z "
        "door and negative-z mirror bands gives the potential used to build the grid:"
    )
    st.latex(
        r"\Phi(r,z)=\frac{V_0}{2}\left[-\mathcal B(r,z-\ell-d_1)+\mathcal B(r,z-\ell)"
        r"-\mathcal B(r,z+\ell)+\mathcal B(r,z+\ell+d_2)\right]"
    )

    st.markdown("### Why the integrand is finite at k = 0")
    st.markdown(
        "The expression sin(kz)/k has a removable, not a physical, singularity. NumPy defines "
        "sinc(u) = sin(πu)/(πu), including its value at zero, so the code "
        "evaluates the identical stable expression"
    )
    st.latex(
        r"\frac{\sin(kz)}{k}=z\,\operatorname{sinc}\!\left(\frac{kz}{\pi}\right),\qquad"
        r"\lim_{k\to0}\frac{\sin(kz)}{k}=z"
    )
    st.markdown(
        "This changes neither the equation nor the potential; it supplies the exact value of one "
        "quadrature point. All lengths remain in millimetres, so kR, kr, and kz are dimensionless."
    )

    st.markdown("### Infinite integral, user cutoff study, and production convergence")
    st.markdown(
        "A finite user-selected kₘₐₓ is a sensitivity probe: changing it shows how much of "
        "the infinite tail has been omitted. It never silently replaces the production grid. For "
        "production, the literal four-term integral is evaluated at increasing cutoffs until "
        "successive values agree at all geometry-dependent probes within a voltage-scaled tolerance. "
        "The selected cutoff, sample count, and last difference are saved."
    )
    st.markdown(
        "After that check, the dense grid uses the residue identity of the same integral for speed. "
        "If αₙ is the nth positive zero of J₀, then"
    )
    st.latex(
        r"\mathcal B(r,z)=\operatorname{sgn}(z)\left[1-2\sum_{n=1}^{\infty}"
        r"\frac{J_0(\alpha_n r/R)}{\alpha_n J_1(\alpha_n)}e^{-\alpha_n|z|/R}\right],\qquad"
        r"J_0(\alpha_n)=0"
    )
    st.markdown(
        "This is an accelerated representation of Bertram’s function, not a different potential "
        "model. Every new grid is checked against the literal I₀(kr)/I₀(kR) integral. No "
        "interior value is offset, clipped, sign-corrected, or forced to zero."
    )
    st.markdown(
        """
<div class="article-note article-warning"><b>Grounded surface versus vacuum interior.</b> The central <i>electrode surface</i> is exactly 0 V. The on-axis well center is inside the bore, where the unique Laplace solution also receives contributions from the finite powered end groups. It may therefore be small but nonzero. The maximum principle requires the exact interior value to remain between the imposed boundary extremes, 0 and V₀; a meaningful negative value would fail the numerical audit rather than be accepted or clipped.</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("## 3 · Magnetic-field map and interpolation")
    st.markdown(
        "A calculated-field run reads tabular x, y, z, Bₓ, Bᵧ, B_z values, verifies a complete "
        "regular tensor grid, converts source metres to working millimetres once, and keeps the "
        "field in tesla. Each component is evaluated by trilinear interpolation. No extrapolation "
        "or analytic fit is used. If only nonnegative y is supplied, the declared symmetry is"
    )
    st.latex(
        r"B_x(x,-y,z)=B_x(x,y,z),\qquad B_y(x,-y,z)=-B_y(x,y,z),\qquad"
        r"B_z(x,-y,z)=B_z(x,y,z)"
    )
    _symbols(
        st,
        [
            ("Bₓ,Bᵧ,B_z", "Cartesian magnetic-field components", "T"),
            ("|B|", "magnitude √(Bₓ²+Bᵧ²+B_z²)", "T"),
        ],
    )
    st.markdown(
        "The input audit reports duplicate or missing nodes, non-finite values, coordinate ranges, "
        "and disagreement between any stored |B| column and the components. A trajectory is "
        "valid only when its birth point, initialized guiding center, and all RK4 stages remain in "
        "the validated interpolation domain."
    )

    st.markdown("## 4 · Turning a beam image into decay vertices")
    st.markdown(
        "A TIFF can contain multiple pages or several exposures on one page. The selected image "
        "and crop are explicit inputs. Several background regions (BG 1, BG 2, …) can be drawn "
        "directly on the image. A plane is fitted only to those pixels and subtracted everywhere:"
    )
    st.latex(r"b(x,y)=c_0+c_xx+c_yy,\qquad I_{corr}(x,y)=I_{image}(x,y)-b(x,y)")
    st.markdown(
        "Raw intensity is the default. Squaring is used only when an acquisition calibration "
        "explicitly defines proportional signal as the square of a scanner code; squaring an "
        "already linear image would distort the source. A two-dimensional Gaussian fit determines "
        "the beam center. Each pixel contributes linearly to its two nearest integer-radius bins; "
        "the weighted sum divided by pixel weight forms I(r)."
    )
    st.latex(r"w_i=\frac{\max(0,I(r_i))}{\sum_j\max(0,I(r_j))}")
    st.markdown(
        "The historical convention samples this measured one-dimensional radial curve with von "
        "Neumann rejection: propose r uniformly over the tabulated range and u uniformly "
        "between zero and max I; accept only when u < I(r). Fresh axial and azimuthal "
        "coordinates are then drawn."
    )
    st.latex(
        r"z_0\sim U(z_{min},z_{max}),\quad\varphi_0\sim U(0,2\pi),\quad"
        r"x_0=r_0\cos\varphi_0,\quad y_0=r_0\sin\varphi_0"
    )
    st.markdown(
        "The optional area weighting multiplies each nonnegative circular mean by its annular area before interpolation. Use it to test a source specified per unit area. Keep the historical convention for comparison with the original runs."
    )
    st.latex(r"A_i=\pi[(r_i+\Delta r/2)^2-\max(0,r_i-\Delta r/2)^2]")
    st.markdown(
        "A positive radius limit restricts the profile at the source plane. The excluded fraction is the integral of the omitted tail divided by the integral of the full linear interpolant. Zero keeps the full profile. You can enter the angle directly or calculate it from the radii. The reference plane stays fixed when the simulated axial range changes."
    )
    st.latex(
        r"\theta_{\rm geom}=\arctan\left(\frac{r_2-r_1}{L}\right)\simeq\frac{r_2-r_1}{L},\qquad"
        r"r_0=\left[1+\frac{(z_{up}-z_0)\tan\theta_{div}}{r_1}\right]r_i"
    )
    _symbols(
        st,
        [
            ("rᵢ", "radius sampled from the upstream image profile", "mm"),
            ("r₀", "radius assigned to the decay vertex after divergence", "mm"),
            ("r₁,r₂", "measured upstream and downstream beam radii", "mm"),
            ("L", "distance between those beam measurements", "mm"),
            ("z_up−z₀", "distance traveled downstream from the upstream reference", "mm"),
        ],
    )

    st.markdown("## 5 · Recoil energy and an isotropic initial velocity")
    st.markdown(
        "The recoil kinetic energy T is sampled by von Neumann rejection from the normalized "
        "Nachtmann shape. The overall weak-interaction normalization cancels after normalization."
    )
    st.latex(r"\frac{dW}{dT}=T_1T_2")
    st.latex(
        r"T_1=\frac{\Sigma\Delta^3G_V^2}{2^5\pi^3(1+2\delta)}"
        r"\left(\frac{\sigma-x^2}{\sigma}\right)^2\sqrt{1-\sigma}"
    )
    st.latex(
        r"T_2=2\left(1+\frac{x^2}{\sigma}-\sigma\right)"
        r"-\frac{2}{3}\left(\frac{\sigma-x^2}{\sigma}\right)(1-\sigma)"
        r"+\lambda^2\left[2\left(1+\frac{x^2}{\sigma}+\sigma\right)"
        r"-\frac{2}{3}\left(\frac{\sigma-x^2}{\sigma}\right)(1-\sigma)\right]"
    )
    st.latex(
        r"\Delta=m_n-m_p,\quad\Sigma=m_n+m_p,\quad\delta=\frac{\Delta}{\Sigma},\quad"
        r"\sigma=1-\frac{2m_nT}{\Delta^2},\quad x=\frac{m_e}{\Delta},\quad"
        r"\lambda=\frac{G_A}{G_V}"
    )
    _symbols(
        st,
        [
            ("W(T)", "decay probability accumulated through recoil energy T", "1"),
            ("mₙ,m_p,m_e", "neutron, proton, and electron mass energies in this formula", "MeV"),
            ("G_V,G_A", "vector and axial-vector weak couplings", "natural units"),
            ("λ", "axial-to-vector coupling ratio", "1"),
        ],
    )
    st.markdown(
        "The largest recoil speed is about 1.3 × 10⁻³ c, so production uses one internally "
        "consistent nonrelativistic relation:"
    )
    st.latex(r"v=\sqrt{\frac{2eT}{m_p}}")
    st.markdown(
        "Uniform direction means uniform solid angle, not a uniformly drawn polar angle. Drawing "
        "v_z uniformly from −v to +v, followed by an independent azimuth, is exactly "
        "the isotropic construction:"
    )
    st.latex(
        r"v_z\sim U(-v,v),\quad\theta_0\sim U(0,2\pi),\quad"
        r"a=\frac{\sqrt{v^2-v_z^2}}{v},\quad"
        r"v_x=av\cos\theta_0,\quad v_y=av\sin\theta_0"
    )

    st.markdown("## 6 · Why the guiding center is followed")
    st.markdown(
        "A proton circles the magnetic field rapidly while the center of that small orbit moves "
        "along a field line. Resolving every cyclotron turn would add enormous cost without "
        "changing the end-barrier question. The model retains the cyclotron energy through the "
        "magnetic moment while transporting the orbit center."
    )
    st.latex(r"r_c=\frac{m_pv_\perp}{eB_{birth}},\qquad v_\perp=\sqrt{v_x^2+v_y^2}")
    st.markdown(
        "For a positive, predominantly axial birth field, substituting "
        "sin θ₀ = v_y/v⊥ and cos θ₀ = v_x/v⊥ avoids the quadrant "
        "ambiguity of tan⁻¹(v_y/v_x):"
    )
    st.latex(
        r"x_{gc}=x_0+\frac{m_pv_y}{eB_{birth}},\qquad"
        r"y_{gc}=y_0-\frac{m_pv_x}{eB_{birth}},\qquad z_{gc}=z_0"
    )
    st.markdown(
        "The cyclotron radius uses the field magnitude at the birth point. The first adiabatic "
        "invariant is initialized with the field at the guiding center, where transport begins:"
    )
    st.latex(r"\mu=\frac{m_pv_\perp^2}{2B_{gc}},\qquad E_0=T_0+\Phi(\mathbf r_{gc})")
    st.latex(r"T_\parallel(\mathbf r)=E_0-\Phi(\mathbf r)-\frac{\mu|\mathbf B(\mathbf r)|}{e}")
    _symbols(
        st,
        [
            ("r_c", "initial cyclotron/Larmor radius", "m (converted to mm for coordinates)"),
            ("μ", "first adiabatic invariant", "J T⁻¹"),
            ("E₀,T₀,T∥", "total, birth kinetic, and parallel energies", "eV"),
            ("e", "positive elementary charge", "C"),
        ],
    )

    st.markdown("## 7 · Equal-time guiding-center RK4 transport")
    st.markdown(
        "The field at the birth point fixes a constant time step for that proton. The multiplier "
        "is a numerical convergence choice used by the core calculation, not a plotting option."
    )
    st.latex(r"T_c=\frac{2\pi m_p}{eB_{birth}},\qquad\Delta t=5T_c")
    st.latex(
        r"\frac{dx_{gc}}{dt}=v_z\frac{B_x}{B_z}=f(x,y,z),\qquad"
        r"\frac{dy_{gc}}{dt}=v_z\frac{B_y}{B_z}=g(x,y,z)"
    )
    st.latex(r"K_1=\Delta t\,f(x,y,z),\quad L_1=\Delta t\,g(x,y,z)")
    st.latex(
        r"K_2=\Delta t\,f(x+K_1/2,y+L_1/2,z+v_z\Delta t/2),\quad"
        r"L_2=\Delta t\,g(x+K_1/2,y+L_1/2,z+v_z\Delta t/2)"
    )
    st.latex(
        r"K_3=\Delta t\,f(x+K_2/2,y+L_2/2,z+v_z\Delta t/2),\quad"
        r"L_3=\Delta t\,g(x+K_2/2,y+L_2/2,z+v_z\Delta t/2)"
    )
    st.latex(
        r"K_4=\Delta t\,f(x+K_3,y+L_3,z+v_z\Delta t),\quad"
        r"L_4=\Delta t\,g(x+K_3,y+L_3,z+v_z\Delta t)"
    )
    st.latex(
        r"x'=x+\frac{K_1+2K_2+2K_3+K_4}{6},\quad"
        r"y'=y+\frac{L_1+2L_2+2L_3+L_4}{6},\quad z'=z+v_z\Delta t"
    )
    st.markdown(
        "The current v_z is held fixed across the four sub-stages, matching the defined "
        "equal-time algorithm. At the completed proposal, field and potential are interpolated "
        "again and the next speed follows from conservation of energy:"
    )
    st.latex(r"|v_z'|=\sqrt{\frac{2e\,T_\parallel(\mathbf r')}{m_p}}")
    st.markdown(
        "If T∥ < 0, the proposal is rejected, the previous valid point is kept, and the "
        "direction of v_z is reversed. The RK4 weights are exactly 1, 2, 2, 1 divided by six. "
        "Vector batching evaluates independent protons together; it does not reuse vertices or "
        "alter the coefficients."
    )

    st.markdown("## 8 · Trapped, untrapped, and numerical failure")
    st.markdown(
        "A proton is trapped only after a valid reflection at one powered end and a second valid "
        "reflection at the other. Crossing an open trap end is untrapped. A birth point, guiding "
        "center, or RK4 stage outside a supplied field/potential domain is neither category; the "
        "run is flagged until the input coverage is corrected."
    )
    st.markdown(
        "Maximum trajectory steps is the safety ceiling on core time steps for one proton. Reaching "
        "it means convergence has not been demonstrated. Strict source coverage draws the requested "
        "population once and rejects the run if any proposal is unsupported. Conditional sensitivity "
        "rejects only each unsupported proposal and draws a replacement; it does not restart the run, "
        "and its rejection count is saved."
    )

    st.markdown("## 9 · Stopping rules and uncertainty")
    st.markdown(
        "For a fixed number N of decay vertices, the trapped fraction and binomial error are"
    )
    st.latex(
        r"\widehat p=\frac{N_T}{N},\qquad"
        r"\sigma_{\widehat p}=\sqrt{\frac{\widehat p(1-\widehat p)}{N}}"
    )
    st.markdown(
        "For a run that stops when a fixed target N_T has been trapped, the required number of "
        "vertices is negative-binomial. Delta propagation gives"
    )
    st.latex(
        r"\widehat p=\frac{N_T}{N},\qquad"
        r"\sigma_{\widehat p}\simeq\widehat p\sqrt{\frac{1-\widehat p}{N_T}}"
    )
    st.markdown(
        "The application stores the stopping rule and uncertainty method and displays uncertainty "
        "to six decimal places. Historical source-count arithmetic, when needed to reproduce a "
        "published table, stays separate from uncertainty for newly generated runs."
    )

    st.markdown("## 10 · What is averaged or omitted")
    st.markdown(
        "The guiding-center approximation averages cyclotron phase and assumes fields vary slowly "
        "across one Larmor radius. The baseline omits proton–gas collisions, space charge, surface "
        "charging, non-axisymmetric electrostatic defects, relativistic transport corrections, and "
        "field extrapolation. Bundled synthetic inputs exercise the workflow but are not experimental evidence."
    )

    st.markdown("## 11 · Minimum validation before scientific use")
    st.markdown(
        "1. Confirm the trap family, electrode IDs, individual lengths and gaps, voltage, radius, and coordinate direction.\n"
        "2. Demonstrate literal Bertram cutoff convergence and convergence of the exported radial/axial potential grid.\n"
        "3. Audit magnetic-grid completeness and birth, guiding-center, and RK4-stage coverage.\n"
        "4. Compare sampled recoil-energy and birth-radius histograms with their input densities.\n"
        "5. Repeat with a smaller time-step multiplier and a larger step ceiling; require stable counts and zero numerical failures.\n"
        "6. Save the seed, stopping rule, source names, TIFF page/crop/BG regions, electrode membership, voltages, geometry, numerical settings, and uncertainty method."
    )

    st.markdown("## References")
    st.markdown(
        "- R. Biswas, doctoral dissertation, Chapter 5 and appendices, ProQuest 31555667 (2024).\n"
        "- O. Nachtmann, “Relativistic corrections to the recoil spectrum in neutron beta decay,” "
        "*Zeitschrift für Physik* **215** (1968).\n"
        "- J. S. Nico et al., “Measurement of the neutron lifetime by counting trapped protons in "
        "a cold neutron beam,” *Physical Review C* **71**, 055502 (2005).\n"
        "- J. Byrne and P. G. Dawber, “Bertram revisited: an analytic approximation in ion traps,” "
        "*Nuclear Instruments and Methods A* **332** (1993)."
    )
    st.caption(f"Scientific method article · Segmented Proton Trap Simulation Studio {version}")
