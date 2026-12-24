# Proton trap nonlinearity
Ripan Biswas | Python and Streamlit | Version 1.3.1

[![Simulation checks](https://github.com/ripan711/proton-trap-simulator-python/actions/workflows/tests.yml/badge.svg)](https://github.com/ripan711/proton-trap-simulator-python/actions/workflows/tests.yml)

How does trap nonlinearity affect the measured free neutron lifetime in the BL2 experiment?

I studied this question as part of my PhD research at Tulane University, working on the BL2 neutron lifetime experiment at the National Institute of Standards and Technology (NIST).

A free neutron is unstable and decays into a proton, an electron, and an electron antineutrino with a mean lifetime of about 880 seconds. The BL2 experiment measures this lifetime by passing a cold neutron beam through a segmented quasi-Penning trap, counting the trapped decay protons, and determining the number of neutrons within a well-defined decay volume. Ideally, the ratio of proton to neutron count rates should increase linearly with trap length. However, small magnetic field variations near the ends of the trap, finite neutron beam divergence, and slight variations in electrode and spacer dimensions cause departures from this linear relationship, known as **trap nonlinearity**.

I developed this Python project to investigate these effects using Monte Carlo simulations that track proton guiding-center trajectories through the segmented trap and to calculate the corresponding neutron lifetime corrections for both the Mark II and Mark III traps. The project includes an interactive Streamlit dashboard that allows you to modify trap geometry, adjust experimental parameters, visualize proton trajectories, and explore how individual systematic effects contribute to trap nonlinearity. There is also an [Igor Pro edition](https://github.com/ripan711/proton-trap-simulator-igor), which can set different voltages on the door and the mirror.

[Full dashboard](docs/screenshots/00-full-overview.png) · [Length scan](docs/screenshots/10-length-scan.png) · [Equations and assumptions](METHODS.md) · [All screenshots](#screenshots)

![Mark II electrode layout and a 10,000-vertex run](docs/screenshots/01-overview.png)

## At a glance

| Part | What is in it |
| --- | --- |
| Physics | Bertram solution for the electric potential, a mapped magnetic field, the neutron decay recoil spectrum and guiding-center motion with fourth-order Runge-Kutta steps |
| Traps | Mark II and Mark III, with nominal or individual electrode lengths |
| Study cases | Eleven combinations of field, beam profile, divergence and electrode lengths, so their effects can be compared |
| Speed | 10,000 protons in 3.13 seconds for the run shown here |
| Dashboard | Ten workspaces, from the electrode layout to the corrected rate ratios |
| Records | Seed, settings and input hashes saved with the run history |
| Tests | 125 tests, run by GitHub on Python 3.11 and 3.12 after every push |

## One run from start to finish

I used the Mark II dimensions from [Nico et al.](Nico2005.tsv) with five grounded electrodes and 800 V on both ends. Case 5 samples a divergent beam and follows the calculated magnetic field. The public example uses **synthetic field maps and a synthetic beam image**. The count below illustrates the simulation and carries no experimental lifetime result.

| Decay vertices | Trapped | Escaped | Unresolved | Trapped fraction |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 3,343 | 6,657 | 0 | 0.3343 ± 0.0047 |

![Energy and radius distributions with simulated proton outcomes](docs/screenshots/08-event-diagnostics.png)

The shaded regions mark the mirror, grounded electrodes and door. The lower plots show where each proton was born. The transverse scale in the 3D view is enlarged.

## How the simulation works

### Build the trap

![Magnetic field, potential, electrodes and beam for the Mark II trap](overview.png)

Three electrodes at each end sit at 800 V and the five between them are grounded. This makes a flat valley with a hill on either side. A proton from neutron decay has at most 751 eV, so one born on the valley floor cannot climb out. The magnetic field keeps it close to the axis.

| Potential inside the electrodes | Field along the trap |
| --- | --- |
| [![Electrostatic potential inside the Mark II electrodes](docs/screenshots/02-trap-potential.png)](docs/screenshots/02-trap-potential.png) | [![Magnetic field along the axis and off axis](docs/screenshots/04-magnetic-field.png)](docs/screenshots/04-magnetic-field.png) |

The field starts at 3.2 T, stays near 4.6 T through the trap and falls to 4.3 T at the upstream end. Those weaker ends are one source of the nonlinearity.

### Find where the protons start

A proton starts where a neutron decays, so the beam image sets the starting points. I mark four background regions around the beam, fit a plane to them and subtract it. The corrected image is averaged in rings to get the radial profile.

| Background regions | Before and after subtraction |
| --- | --- |
| [![Four background regions marked around the beam](docs/screenshots/05a-background-selection.png)](docs/screenshots/05a-background-selection.png) | [![Beam images and the radial profile](docs/screenshots/05-beam-and-profile.png)](docs/screenshots/05-beam-and-profile.png) |

The decay spectrum sets the energy. It ends at 751 eV and has a mean of 357 eV. With both in place, the Monte Carlo page is ready to run.

| Proton recoil energy | The run |
| --- | --- |
| [![Recoil energy spectrum for neutron decay](docs/screenshots/06-recoil-spectrum.png)](docs/screenshots/06-recoil-spectrum.png) | [![Monte Carlo settings and event counts](docs/screenshots/07-monte-carlo.png)](docs/screenshots/07-monte-carlo.png) |

### Follow them through the trap

| Where 10,000 protons were born | One trapped proton |
| --- | --- |
| [![Birth positions inside the electrodes, colored by outcome](docs/screenshots/09c-3d.png)](docs/screenshots/09c-3d.png) | [![Guiding center of a trapped proton](docs/screenshots/09b-orbit.png)](docs/screenshots/09b-orbit.png) |

On the left, green protons stayed in the trap. Red ones left downstream and orange ones left upstream. Look at the orange patch inside the mirror. Those protons were born high on the mirror hill with enough energy to cross the whole trap and go over the door.

On the right is a single trapped proton. The dashboard plays its motion as an animation. It turns back at one end after about 0.07 microseconds and at the other after about 0.79 microseconds.

### Measure the nonlinearity

![Trapped fraction, fit residuals and correction factors for eight trap lengths](docs/screenshots/10-length-scan.png)

The length scan is the main use of the program. It covers eight trap lengths, from three to ten grounded electrodes, and runs each one again with an ideal trap. That is 160,000 simulated decays. In the top plot the points sit close to a straight line. The middle plot takes the line away so the small departures can be seen. The bottom plot gives the correction factor at each length.

With 10,000 decays per point, six of the eight factors agree with 1 within one error bar. This quick scan shows the method. A correction to a measured lifetime needs many more protons.

<p align="center"><a href="docs/screenshots/11-rate-ratios.png"><img src="docs/screenshots/11-rate-ratios.png" width="620" alt="Rate ratio worksheet with invented practice data"></a></p>

The last page applies the factors to measured count ratios, fits the slope again and reports the change in lifetime. The ratios in this picture are invented for practice.

## Run locally

Use Python 3.11 or 3.12. Unzip the project and open a terminal in the folder containing this file. On macOS or Linux, run the following command.

```bash
bash run_dashboard.command
```

On Windows, open `run_dashboard.bat`. The first launch creates a local environment and downloads the dependencies. The dashboard listens on the loopback address. To install by hand, run these commands in a fresh Python environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

## Reproduce the example

1. In **Trap geometry**, choose Mark II, door start 1, five grounded electrodes and the individual measured dimensions. Leave the end voltage at 800 V.
2. Keep the bundled synthetic field and beam. In **Beam laboratory**, check the four background regions and planar subtraction. Use the full radial profile and the default radial mean.
3. Under **5 · Monte Carlo**, choose Case 5 and enter a divergence of 0.0021 rad. Set the interactive sample to 10,000 vertices, turn off random seeding and enter 711.
4. Open **Monte Carlo**, clear **Fixed trapped-proton target** and click **Run simulation**. Check the unresolved count before interpreting the result. Download the result and settings to keep a record.
5. Open **Scans & corrections**. Select lengths 3 through 10, turn off the fixed trapped target, use 10,000 vertices per configuration and include ideal Case 1. Click **Run quick trap-length scan**.

The door stays fixed during the length scan. The mirror moves to smaller z as the grounded region grows. At each length the correction is the ideal trapped fraction divided by the selected model’s trapped fraction. In this short scan the error bars are large. Increase the statistics before interpreting the differences between lengths.

![Potential across the Mark II bore and along the trap](docs/screenshots/03-potential-map.png)

## Screenshots

These views come from the public app running locally. The rate worksheet uses its own practice values. It is separate from the Monte Carlo scan.

- [Mark II electrode layout and result](docs/screenshots/01-overview.png)
- [Full Overview with event distributions and saved results](docs/screenshots/00-full-overview.png)
- [Electrostatic potential inside the electrodes](docs/screenshots/02-trap-potential.png)
- [Potential as a function of radius and axial position](docs/screenshots/03-potential-map.png)
- [Synthetic field along the axis and off axis](docs/screenshots/04-magnetic-field.png)
- [Selecting background regions around the beam](docs/screenshots/05a-background-selection.png)
- [Beam before and after subtraction, with the radial profile](docs/screenshots/05-beam-and-profile.png)
- [Recoil energy distribution for neutron decay](docs/screenshots/06-recoil-spectrum.png)
- [Monte Carlo settings and event counts](docs/screenshots/07-monte-carlo.png)
- [Recoil energies, birth positions and trapping outcomes](docs/screenshots/08-event-diagnostics.png)
- [Trap geometry, field lines and proton birth positions](docs/screenshots/09c-3d.png)
- [Guiding center of a trapped proton](docs/screenshots/09b-orbit.png)
- [Length scan, fit residuals and correction factors](docs/screenshots/10-length-scan.png)
- [Rate ratio worksheet with invented practice data](docs/screenshots/11-rate-ratios.png)

## Batch work

Install the local package in the active environment. The CLI uses YAML files from `examples`. The dashboard uses its own JSON format.

```bash
python -m pip install -e .
bl2-trap simulate examples/mark_iii_case1_ideal.yaml
bl2-trap simulate examples/mark_iii_case4_quick.yaml --bfield data/public_demo/bfield --beam-npy data/public_demo/synthetic_beam.npy -o outputs/profile.json
```

The first command after installation writes `outputs/simulation.json`. Specify a new output name for each run. Record the seed and batch size when comparing fixed-target runs. Changing the batch size can change the order of the random draws.

## Tests

```bash
python -m pip install -e ".[app,dev]"
python -m pytest -q
python scripts/check_dashboard.py
python scripts/check_public.py
```

The dashboard check runs a short scan and changes the field geometry, voltage and radial weighting. The public file check inspects the Git index when available and regenerates both example inputs. Review the staged changes before publishing. Keep experimental files, exports, updated notebooks and local configurations outside this repository.

## Code map

| Question | Start here |
| --- | --- |
| Which electrodes are active? | `geometry.py`, `cases.py` |
| Where do protons start? | `beam.py`, `recoil.py` |
| How are the fields evaluated? | `electrostatic.py`, `bfield.py` |
| What counts as trapped? | `source_rk4_batch.py`, `simulation.py` |
| How are errors and slopes calculated? | `correction.py`, `analysis.py` |

These modules live in `src/bl2_trap`. The three notebooks are short, executable examples.

## Field and beam settings

Use **Enter divergence angle directly** to set the angle in radians. The initial value is 0.0021. Clear the checkbox to use the geometric half-angle from the radii and separation. Select the small-angle formula for a direct comparison with Eq. 5.15. Older configurations retain the original approximation. Only divergent cases apply it. The source plane and simulation limits are independent.

Set **Upstream radius limit** to zero for all radii. A positive value creates a restricted source. The app reports the probability removed. With an image and calculated field, open **Monte Carlo** and choose **Check beam coverage**. If you set a radius limit, the check runs twice, once with that limit and once with all radii. The table separates births, initial guiding centers, RK4 stages and last accepted positions. It retains every draw and brackets the sample fraction when the grid cannot resolve a trajectory. Save the coverage JSON with the run settings.

A length scan holds the selected door fixed. A position scan moves the whole well. The plot can use either the first grounded electrode or the first door electrode. Both appear in the exported table.

## Demonstration inputs

The mapped example reads nine field planes with 6,800 vectors per plane. A uniform run uses the selected field strength directly.

The beam is circular, with a narrow core, a faint shoulder and a smooth cutoff at 5 mm. The sloping plane is known, so the subtracted peak can be checked against 51,000 arbitrary units. The magnetic field is a synthetic paraxial solenoid model on the same nine-plane grid used in the public Igor package. Run `python scripts/check_public.py` to regenerate both inputs in a temporary directory and compare them with the distributed files.


## Repeating a run

In **5 · Monte Carlo**, leave **Draw a new seed for each run or scan** off to repeat a fixed sample. Turn it on for a fresh draw. A scan draws once and records its starting seed and the individual seeds. Plot changes leave the seed alone. For a replay, enter the saved seed and restore the same model, input files, stopping rule and batch size. Use **Force recomputation** if an identical sample is already cached.

The history records each calculation, including the ideal references, four field and beam combinations, position scans and repeats. A cache lookup adds no row. Download CSV or JSON before closing the session. The file contains input names, settings and hashes. Keep logs made with local research inputs private.

Read **beam_image_id** for the file and one-based frame, **angle_mrad** for the applied half-angle and **first_door_center_mm** for the center of the first numbered door electrode. The central bounds describe grounded metal and internal spacers. The well bounds include the two end spacers. **stack_json** contains the actual face coordinates. **setup_json** captures the controls at the start of a calculation. A scan point can differ from the controls, so use the row's geometry, model and seed for that point.

Open **Nico 2005 | Mark II dimensions** in the sidebar or read [Nico2005.tsv](Nico2005.tsv). Spacer 1 follows electrode 1 on the upstream end. The uncertainty reported in [Table I](https://doi.org/10.1103/PhysRevC.71.055502) is 0.005 mm. In **Trap geometry**, choose individual lengths to use this table. For a scan, check the dimension source on each row. An ideal reference uses nominal dimensions.

In **Beam laboratory**, place rectangles away from the beam and inspect the corrected image. Use the fitted plane if the background slopes across the detector. Mean and median subtract one level. Overlapping rectangles count once. In Python the upper pixel limit is excluded. To copy an inclusive Igor box into Python, add one to each upper limit.

The Python solver uses the same bias on both ends. Use the Igor edition for a study with unequal voltages. The programs have different random generators. Compare their fields, geometry and statistical estimates rather than individual event sequences.

## References

R. Biswas, *Precise Measurement of the Free Neutron Lifetime Using an Improved In-beam Technique*, Tulane University, 2024. See Chapter 5 for the simulation and Appendix B for the scan design.

J. S. Nico et al., *Measurement of the neutron lifetime by counting trapped protons in a cold neutron beam*, [Physical Review C 71, 055502](https://doi.org/10.1103/PhysRevC.71.055502) (2005), Table I.
