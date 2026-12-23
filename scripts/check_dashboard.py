"""Exercise the Streamlit session with synthetic inputs and a small scan."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def check_dashboard():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=120).run()

    def check():
        assert not app.exception and not app.error, [x.value for x in [*app.exception, *app.error]]

    def page(label):
        app.sidebar.radio[0].set_value(label).run()
        check()

    def click(label):
        next(x for x in app.button if x.label.startswith(label)).click().run()
        check()

    for option in app.sidebar.radio[0].options:
        page(option)
    page("Scans & corrections")
    app.multiselect[0].set_value([3, 4, 5])
    app.checkbox(key="scan_fixed_trapped").uncheck()
    app.number_input(key="scan_count").set_value(100).run()
    click("Run quick")
    rows = app.session_state["last_scan"]
    assert len(set(rows.seed) | set(rows.ideal_seed)) == 6
    assert rows.door_low_mm.nunique() == 1 and rows.mirror_high_mm.is_monotonic_decreasing
    log = app.session_state["result_history"]
    assert len(log) == 6 and len({r["seed"] for r in log}) == 6
    assert all(r["mirror_high_mm"] < r["door_low_mm"] for r in log)
    app.multiselect(key="slosh_positions").set_value([1, 2]).run()
    app.checkbox(key="slosh_fixed_trapped").uncheck().run()
    app.number_input(key="slosh_count").set_value(50).run()
    click("Run live")
    recent_rows = app.session_state["result_history"][-2:]
    assert recent_rows[0]["door_low_mm"] > recent_rows[1]["door_low_mm"]
    app.number_input(key="scenario_count").set_value(50).run()
    click("Run B")
    recent_rows = app.session_state["result_history"][-4:]
    assert sum(r["beam_image_id"] == "None" for r in recent_rows) == 2
    assert all(r["centroid_x_px"] is not None for r in recent_rows if r["beam_image_id"] != "None")
    for row in recent_rows:
        if row["operation"].startswith("B1"):
            assert row["magnetic_field_files"].split("; ") == [
                f"BL2Bfield{j:02d}.txt" for j in range(9)
            ]
        if row["operation"].endswith("r1"):
            assert abs(row["centroid_x_px"] - 50) < 1 and abs(row["centroid_y_px"] - 50) < 1
    app.number_input(key="repeat_count").set_value(2).run()
    app.number_input(key="repeat_vertices").set_value(50).run()
    click("Run repeated")
    recent_rows = app.session_state["result_history"][-2:]
    assert all(r["operation"] == "Repeat" and r["decay_vertices"] == 50 for r in recent_rows)
    page("Rate ratios")
    next(x for x in app.selectbox if x.label == "Factor source").set_value(
        "Latest length scan"
    ).run()
    check()
    app.number_input(key="geom_voltage").set_value(870.0).run()
    check()
    assert app.session_state["last_scan"] is None
    page("Overview")
    app.selectbox(key="geom_kind").set_value("mark_iii").run()
    assert app.metric[0].value == "2-2-2"
    app.selectbox(key="case_id").set_value(4).run()
    app.selectbox(key="probability_convention").set_value("area_weighted").run()
    page("Monte Carlo")
    app.checkbox(key="production_stopping_rule").uncheck().run()
    app.number_input(key="n_vertices").set_value(500).run()
    click("Run simulation")
    assert app.session_state["last_detailed"].summary.vertices == 500
    app.checkbox(key="random_seed_mode").check().run()
    click("Run simulation")
    first = app.session_state["result_history"][-1].copy()
    assert first["seed_policy"] == "Random"
    app.run()
    assert app.session_state["seed"] == first["seed"]
    click("Run simulation")
    assert app.session_state["result_history"][-1]["seed"] != first["seed"]
    assert app.session_state["result_history"][-2] == first
    app.checkbox(key="random_seed_mode").uncheck().run()
    app.number_input(key="seed").set_value(first["seed"]).run()
    next(x for x in app.checkbox if x.label == "Force recomputation").check().run()
    click("Run simulation")
    replay = app.session_state["result_history"][-1]
    for key in ("trapped", "untrapped", "numerical_failures", "angle_mrad", "beam_image_id"):
        assert first[key] == replay[key]
    app.selectbox(key="probability_convention").set_value("legacy_intensity").run()
    check()
    assert app.session_state["last_detailed"] is None
    page("Overview")
    app.number_input(key="door_start").set_value(3).run()
    app.number_input(key="central").set_value(6).run()
    assert app.number_input(key="door_start").value == 3
    app.number_input(key="sim_z_max").set_value(390.0).run()
    assert app.number_input(key="beam_plane").value == 400.0
    app.number_input(key="sim_z_max").set_value(400.0).run()
    app.number_input(key="manual_divergence_value").set_value(0.0019).run()
    app.checkbox(key="use_manual_divergence").uncheck().run()
    app.checkbox(key="use_manual_divergence").check().run()
    assert app.number_input(key="manual_divergence_value").value == 0.0019
    check()
    print("Dashboard checks passed.")


if __name__ == "__main__":
    check_dashboard()
