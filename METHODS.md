# From one decay to a length correction

## Geometry and source

Electrode 1 is upstream. The field coordinate z increases upstream. Lengths on screen are in millimetres. Field files contain x, y, z in metres and Bx, By, Bz in tesla, with an optional magnitude column. Supply a complete rectilinear grid starting at y = 0. Reflection to negative y preserves Bx and Bz and reverses By. This assumes the magnet has that symmetry.

In a length scan the door stays at the selected upstream electrodes. Adding one grounded electrode moves the mirror downstream, toward smaller z. For a uniform pitch $p$, $d$ electrodes per end, $N$ electrodes in all and door start $s$, the inner face of the door is at $z_N+(N-s-d+1)p$. Here $z_N$ is the downstream edge of the last electrode. The inner face of the mirror lies $np+g$ below that coordinate for $n$ grounded electrodes and gap $g$. A measured stack uses each length and each intervening gap separately. A slosh scan advances the entire pattern. The first grounded electrode is $s+d$.

The electric potential inside the cylindrical wall follows the Bertram solution. For a unit step at the origin, the response is

$$
F(r,z)=\frac{2}{\pi}\int_0^\infty
\frac{I_0(kr)}{I_0(kR)}\frac{\sin(kz)}{k}\,dk.
$$

A powered interval from a to b contributes $V_0[F(r,z-a)-F(r,z-b)]/2$. Add the mirror and door contributions. The solver checks the series representation against numerical integration at selected points. This check concerns the potential. Transport also depends on the interpolation mesh and the time step.

The default source draws z uniformly over 400 mm. A line source has zero birth radius. For an image, subtract the selected background, fit the center, and average the intensity in circular bins. The historical method samples the radial mean by rejection. Area weighting multiplies the mean by the annular area before sampling. Use this option when the intensity represents a density per unit area. These two choices give different radial distributions.

With upstream radius $r_1$, downstream radius $r_2$ and separation $L$, the geometric half-angle is $\operatorname{atan2}(r_2-r_1,L)$. The optional small-angle prescription is $\theta\simeq(r_2-r_1)/L$. The birth radius is

$$
r_0=r_i\left[1+\frac{(z_{up}-z_0)\tan\theta}{r_1}\right].
$$

The angle starts at 0.0021 rad. Enter another angle directly or choose the calculation from radii. The reference plane stays at 400 mm unless you move it. Changing the simulated z interval does not change the reference plane. A nondivergent case applies zero.

The planar, median and constant background options retain signed pixel residuals through the circular average. Clipping each pixel first would turn zero-mean fluctuations into positive counts. Negative ring means receive zero sampling weight. The normalized tabulated weights sum to one. Between nodes the sampler interpolates linearly. Its cumulative distribution is the normalized integral of that interpolant. When a radius limit is set, the displayed excluded probability is the area of the omitted tail divided by the total area before the limit. The radius limit is applied at the reference plane before divergence. Zero preserves the full profile.

The recoil distribution follows the factorized expression in Eq. 5.18. The implementation uses an explicit 0 to 751 eV grid. The velocity direction is isotropic. The transport model follows the guiding center and conserves the first adiabatic invariant. In SI units,

$$
\mu=\frac{m_p v_\perp^2}{2B},\qquad
K_\parallel=E_{\rm total}-e\phi-\mu B.
$$

Here the energies are in joules. Divide by the elementary charge for electronvolts. The initial potential belongs in the total energy. The equal-time integrator advances along the field and tests for turning points. Trapping requires reflections in both directions. Crossing an axial end gives an escape. A failed interpolation or exhausted step limit gives an unresolved event.

## Counting and uncertainty

For T trapped protons among N vertices, use $p=T/N$. A fixed number of vertices gives the binomial standard error $\sqrt{p(1-p)/N}$. For a fixed trapped target the number of vertices is random. The large-sample error is $p\sqrt{(1-p)/T}$. The expressions agree numerically at the observed counts. Neither includes field, beam or geometry systematics.

For independent ideal and selected samples at length n,

$$
C_n=\frac{p_{1,n}}{p_{r,n}},\qquad
\sigma_C\simeq C_n\sqrt{\frac{1-p_{1,n}}{T_{1,n}}+\frac{1-p_{r,n}}{T_{r,n}}}.
$$

The historical four-count convention is $C_n\sqrt{1/T_1+1/N_1+1/T_r+1/N_r}$. Keep it for comparison with the printed tables. Common seeds across lengths can induce correlations. Use independent seeds for the worksheet fit. A line plotted through a quick scan is an unweighted visual guide.

Strict mode checks the initial vertex and guiding center with a transverse grid margin. Conditional mode replaces unsupported proposals and changes the sampled population. Its rejection counter can include unused proposals from the final batch. When U events remain unresolved in a fixed sample, the possible fraction ranges from $T/N$ to $(T+U)/N$. These bounds describe incomplete classification alone. A scan with unresolved events needs further investigation.

## Reading the field checks

A circular beam limits neutron birth radii. A proton starts on a gyro-orbit whose center depends on its transverse velocity. The code checks the birth and the guiding center separately. The map has rectangular limits in x and y. A radial distance alone cannot tell whether a point is supported.

Every RK4 field query must be inside the grid. A step that reaches an axial end is shortened to that face. Its transverse displacement still has to fit. There is no clamping of x or y. The coverage run bypasses the extra start margin and keeps every draw. It uses a fixed vertex count and equal time steps without spatial completion.

The event table records the last accepted guiding center in `x_gc_last_mm`, `y_gc_last_mm` and `z_gc_last_mm`. An event classified at birth stays at the initial center. A rejected reflection trial contributes to `max_abs_xy_mm` but leaves the last accepted point unchanged. Missing positions mean propagation could not start. The code stops when the outcome is known. It does not predict a detector hit after release.

The first unsupported field query sets `field_exit_stage`. Code 1 means birth, 2 means the initial center, 3 through 5 mean RK4 stages k2 through k4 and 6 means the proposed endpoint. Code 0 means no recorded grid exit. Check the outcome separately for step limits and potential errors.

## Applying a correction

For proton rate divided by monitor rate, $R'=CR$. For the reciprocal input, $Q'=Q/C$. Independent standard errors add in quadrature in relative units. Rows refer to distinct values of n. Combine repeated measurements with their covariance before upload.

The worksheet uses weighted least squares with a free intercept, fitting proton-to-monitor ratio against central electrode count. It reports errors from the supplied absolute variances, chi-square and residuals. With unchanged normalization and a constant pitch, $\Delta\tau/\tau=m_{raw}/m_{corrected}-1$. The two slopes use the same data. Treating them as independent would assign the wrong error to the change. A lifetime in seconds also requires the experimental normalization and its uncertainty budget.

## Values at an electrode edge

Near a face, a finite Bessel series may give different results on opposite sides
of the same floating point coordinate. When the last mode has a decay exponent
below 32, the solver replaces that step with its direct integral. The integral
uses the signed distance to the face and the positive distance to the wall.
Rebuild any potential grid saved by earlier releases before comparing scans.
