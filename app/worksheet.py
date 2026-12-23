"""Rate-ratio worksheet. The example uses arbitrary numbers throughout."""

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bl2_trap.analysis import correct_ratios, fit_lengths


def worksheet(trap, limit, scan, reference=None):
    st.subheader("Apply a length correction")
    st.markdown(
        "Enter one independent rate ratio per trap length. Use the standard error of each ratio, in the same units as the ratio."
    )
    st.latex(
        r"C_n=\frac{T_{1,n}/N_{1,n}}{T_{r,n}/N_{r,n}},\quad R_n'=C_n R_n,\quad \sigma_{R_n'}=R_n'\sqrt{(\sigma_R/R_n)^2+(\sigma_C/C_n)^2}"
    )
    options = ["Example", "CSV or manual entry"]
    if reference is not None:
        options.append("Appendix B counts")
    if scan is not None and "correction_factor" in scan:
        options.append("Latest length scan")
    mode = st.selectbox("Factor source", options, key="factor_source_" + trap)
    reciprocal = st.radio(
        "Input ratio", ["Proton / monitor", "Monitor / proton"], horizontal=True
    ).startswith("Monitor")
    st.caption(
        "A monitor/proton ratio is divided by C. Fits always use proton/monitor. Errors assume independent measurements and factors across lengths."
    )
    n = np.arange(3 if trap == "mark_ii" else 2, limit + 1)
    factors = None
    if mode == "Example":
        st.info(
            "These numbers are invented for practice. Replace the example before analyzing a run."
        )
        r = 0.0003 * (n + 1.5) * (1 + 0.0004 * (n - 5) ** 2)
        df = pd.DataFrame(
            dict(
                central_electrodes=n,
                ratio=1 / r if reciprocal else r,
                sigma=0.003 / r if reciprocal else r * 0.003,
                correction_factor=1 / (1 + 0.0004 * (n - 5) ** 2),
                correction_uncertainty=0.0005,
            )
        )
    else:
        if mode == "Appendix B counts":
            factors = reference.rename(
                columns={
                    "recomputed_correction_factor": "correction_factor",
                    "recomputed_uncertainty": "correction_uncertainty",
                }
            )
            st.caption(
                "Historical four-count errors. These factors are specific to the original reference geometry."
            )
        elif mode == "Latest length scan":
            factors = scan
            if scan.shared_seeds.any():
                st.warning("Repeat the scan with independent seeds before using this diagonal fit.")
                return
            st.caption(
                "Check that the scan geometry, field, beam model and voltage match your measurement."
            )
        if factors is not None:
            n = factors.central_electrodes.to_numpy()
        df = pd.DataFrame(dict(central_electrodes=n, ratio=np.nan, sigma=np.nan))
        if factors is None:
            df["correction_factor"] = np.nan
            df["correction_uncertainty"] = np.nan
        st.download_button("Download blank table", df.to_csv(index=False), "ratios.csv", "text/csv")
        upload = st.file_uploader(
            "Load ratios from CSV", type=["csv"], key="ratios_" + trap + mode + str(reciprocal)
        )
        if upload:
            frame = pd.read_csv(upload)
            if "trap" in frame and not frame.trap.eq(trap).all():
                raise ValueError("Trap in CSV differs from the active trap.")
            if not set(df) <= set(frame):
                raise ValueError("Use the column names from the blank table.")
            df = frame[list(df)]
    key = hashlib.sha256(
        (df.to_csv(index=False) + trap + mode + str(reciprocal)).encode()
    ).hexdigest()[:15]
    data = st.data_editor(df, num_rows="dynamic", hide_index=True, key="sheet_" + key)
    if mode != "Example":
        data = data.dropna(subset=["ratio", "sigma"], how="all")
    if data.empty:
        st.caption("Fill in a row to calculate its correction.")
        return
    if factors is not None:
        data = data.merge(
            factors[["central_electrodes", "correction_factor", "correction_uncertainty"]],
            how="left",
            validate="one_to_one",
        )
    result = correct_ratios(data, reciprocal=reciprocal, max_central=limit)
    result["trap"] = trap
    result["factor_source"] = mode
    if mode == "Latest length scan":
        result["setup"] = scan.setup.iloc[0]
    if len(result) >= 3:
        result, fits = fit_lengths(result)
        fig = go.Figure()
        for label, name, err, color in [
            ("Measured", "proton_ratio", "proton_sigma", "#64748b"),
            ("Corrected", "proton_corrected", "proton_corrected_sigma", "#007e76"),
        ]:
            fig.add_scatter(
                x=result.central_electrodes,
                y=result[name],
                mode="markers",
                name=label,
                error_y=dict(array=result[err]),
                marker=dict(size=9, color=color),
            )
            fig.add_scatter(
                x=result.central_electrodes,
                y=result[name + "_fit"],
                mode="lines",
                line=dict(color=color),
                showlegend=False,
            )
        fig.update_layout(
            xaxis_title="Central electrodes",
            yaxis_title="Proton rate / monitor rate",
            height=355,
            margin=dict(t=15, b=40),
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(fits, hide_index=True)
        if (fits.slope > 0).all():
            st.metric(
                "Relative lifetime change for constant normalization",
                f"{100 * (fits.slope.iloc[0] / fits.slope.iloc[1] - 1):+.4f}%",
            )
            st.caption(
                "This uses the inverse slope. The two slopes share the same measurements. No independent-slope uncertainty is assigned to their ratio."
            )
        st.download_button("Save fits", fits.to_csv(index=False), "fits.csv", "text/csv")
    st.dataframe(result, hide_index=True)
    st.download_button(
        "Save corrected ratios", result.to_csv(index=False), "corrected.csv", "text/csv"
    )
