# Thermometry Equations

This document describes the mathematical models used for MR thermometry, focusing on the proton resonance frequency (PRF) shift method for non-invasive temperature measurement.

## Proton Resonance Frequency Shift Method

The PRF shift method exploits the temperature-dependent chemical shift of water protons. As temperature increases, hydrogen bonds weaken, causing water protons to become more shielded and their resonance frequency to decrease.

### Temperature Change Equation

The temperature change is calculated from the phase difference between a baseline and heated image:

$$
\Delta T = \frac{\Delta \phi}{\alpha \cdot \gamma \cdot B_0 \cdot TE}
$$

Where:

- $\Delta T$ is the temperature change (°C or K)
- $\Delta \phi$ is the phase difference (radians)
- $\alpha$ is the PRF temperature coefficient (ppm/°C)
- $\gamma$ is the gyromagnetic ratio (rad/s/T), approximately $2.675 \times 10^8$ rad/s/T for protons
- $B_0$ is the main magnetic field strength (T)
- $TE$ is the echo time (s)

### PRF Temperature Coefficient

The PRF temperature coefficient $\alpha$ is approximately:

$$
\alpha \approx -0.01 \text{ ppm/°C}
$$

This value is relatively tissue-independent for aqueous tissues but does vary slightly:

- Pure water: $-0.0100$ ppm/°C
- Muscle: $-0.0097$ to $-0.0100$ ppm/°C
- Liver: $-0.0090$ to $-0.0100$ ppm/°C
- Fat: ~0 ppm/°C (fat is insensitive to PRF shift)

The negative sign indicates that the resonance frequency decreases with increasing temperature.

### Phase Accumulation

The phase of a gradient echo signal at time $TE$ is:

$$
\phi = \gamma \cdot B_0 \cdot (1 + \delta(T)) \cdot TE + \phi_0
$$

Where:

- $\delta(T)$ is the temperature-dependent chemical shift (ppm)
- $\phi_0$ includes all temperature-independent phase contributions

The phase difference between temperatures $T$ and $T_0$ is:

$$
\Delta \phi = \phi(T) - \phi(T_0) = \gamma \cdot B_0 \cdot (\delta(T) - \delta(T_0)) \cdot TE
$$

Since $\delta(T) - \delta(T_0) = \alpha \cdot (T - T_0) = \alpha \cdot \Delta T$:

$$
\Delta \phi = \gamma \cdot B_0 \cdot \alpha \cdot \Delta T \cdot TE
$$

## Baseline Subtraction

The PRF method requires a baseline (reference) phase image acquired at a known temperature:

$$
\Delta \phi = \phi_{\text{heated}} - \phi_{\text{baseline}}
$$

### Baseline Drift Correction

Field drift during the measurement can cause errors. Reference regions with known constant temperature can be used for correction:

$$
\Delta \phi_{\text{corrected}} = \Delta \phi_{\text{measured}} - \Delta \phi_{\text{drift}}
$$

Where $\Delta \phi_{\text{drift}}$ is estimated from reference regions (e.g., oil phantoms, unheated tissue).

### Multi-baseline Approaches

To account for motion, multiple baseline images can be acquired and the best match selected:

$$
\Delta \phi = \phi_{\text{heated}} - \phi_{\text{baseline}}^{(k)}
$$

Where $k$ is selected to minimise the phase difference in non-heated regions.

## Temperature Sensitivity

The temperature sensitivity depends on field strength and echo time:

$$
\frac{\partial \phi}{\partial T} = \alpha \cdot \gamma \cdot B_0 \cdot TE
$$

### At 3T with TE = 10 ms:

$$
\frac{\partial \phi}{\partial T} = (-0.01 \times 10^{-6}) \cdot (2.675 \times 10^8) \cdot 3 \cdot 0.01 = -0.080 \text{ rad/°C}
$$

Or approximately **4.6°/°C** (degrees of phase per degree Celsius).

### Optimal Echo Time

For gradient echo sequences, the optimal TE balances sensitivity and SNR:

$$
TE_{\text{opt}} \approx T_2^*
$$

Longer TE provides greater temperature sensitivity but lower SNR due to $T_2^*$ decay.

## Temperature Uncertainty

The temperature uncertainty depends on the phase noise, which is related to the signal-to-noise ratio:

$$
\sigma_T = \frac{\sigma_\phi}{|\alpha| \cdot \gamma \cdot B_0 \cdot TE}
$$

Where the phase noise standard deviation is:

$$
\sigma_\phi \approx \frac{1}{\text{SNR}}
$$

Therefore:

$$
\sigma_T \approx \frac{1}{|\alpha| \cdot \gamma \cdot B_0 \cdot TE \cdot \text{SNR}}
$$

## Multi-echo Thermometry

Using multiple echoes can improve precision by weighted averaging:

$$
\Delta T = \frac{\sum_{j=1}^{n} w_j \cdot \Delta T_j}{\sum_{j=1}^{n} w_j}
$$

Where the optimal weights are:

$$
w_j = \frac{TE_j^2}{\sigma_j^2}
$$

Or using a linear fit through the phase evolution:

$$
\Delta \phi = m \cdot TE
$$

Where $m = \alpha \cdot \gamma \cdot B_0 \cdot \Delta T$.

## Fat-Referenced Thermometry

Fat protons do not exhibit a significant PRF shift with temperature due to the absence of hydrogen bonding. This can be exploited for drift correction:

$$
\Delta T = \frac{\phi_{\text{water}} - \phi_{\text{water,baseline}} - (\phi_{\text{fat}} - \phi_{\text{fat,baseline}})}{|\alpha| \cdot \gamma \cdot B_0 \cdot TE}
$$

## Absolute Temperature Estimation

The PRF method measures temperature changes, not absolute temperature. Absolute temperature can be estimated using:

$$
T_{\text{absolute}} = T_{\text{baseline}} + \Delta T
$$

Alternative methods for absolute temperature include:

- T1-based thermometry (T1 varies with temperature)
- Diffusion-based thermometry (ADC varies with temperature)

### T1 Temperature Dependence

$$
T_1(T) = T_1(T_0) \cdot \exp\left(\frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{T_0}\right)\right)
$$

Where $E_a$ is the activation energy and $R$ is the gas constant.

## Practical Considerations

### Phase Wrapping

Phase values are inherently wrapped to $[-\pi, \pi]$. For large temperature changes:

$$
\Delta \phi_{\text{unwrapped}} = \text{unwrap}(\Delta \phi_{\text{wrapped}})
$$

Phase unwrapping algorithms are required when $|\Delta \phi| > \pi$.

### Motion Correction

Patient motion causes phase changes unrelated to temperature. Strategies include:

1. Navigator echoes for motion tracking
2. Referenceless methods using polynomial fitting
3. Multi-baseline libraries

### Field Inhomogeneity

Static field inhomogeneities $\Delta B_0$ contribute to phase:

$$
\phi_{\text{total}} = \phi_{\text{temperature}} + \gamma \cdot \Delta B_0 \cdot TE
$$

These should remain constant if baseline subtraction is performed correctly.

## Multi-Echo Dual-Resonance Thermometry

The multi-echo dual-resonance method is designed for **ethylene glycol phantom thermometry**, where the sample contains two chemical species with different resonance frequencies (CH₂ and OH groups).

### Dual-Resonance Signal Model

The multi-echo magnitude signal is modelled as:

$$
S(t) = \sqrt{A_1^2 e^{-2R_{2,1}^* t} + A_2^2 e^{-2R_{2,2}^* t} + 2 A_1 A_2 e^{-(R_{2,1}^* + R_{2,2}^*) t} \cos(2\pi \Delta f_{12} t + \Delta\phi_{12})}
$$

Where:

- $A_1, A_2$ are the amplitudes of the two resonance peaks
- $R_{2,1}^*, R_{2,2}^*$ are the R2* relaxation rates (1/s)
- $\Delta f_{12}$ is the frequency difference between the peaks (Hz)
- $\Delta\phi_{12}$ is the initial phase difference (radians)
- $t$ is the echo time (s)

The frequency difference $\Delta f_{12}$ is related to temperature through a substance-specific calibration.

### Temperature-Frequency Relationship for Ethylene Glycol

For ethylene glycol, the temperature-frequency relationship is that of Ammann et al. [7]:

$$
T[\mathrm{K}] = 466.5 - 102.00 \cdot \Delta\delta, \qquad 273 \le T \le 416\ \mathrm{K}
$$

where $\Delta\delta$ is the chemical-shift difference of ethylene glycol in ppm. Ammann et al. do not name the two resonances; Sprinkhuizen et al. [6] and Spees et al. [13] identify them as the hydroxyl and methylene resonances. Since 466.5 K = 193.35 °C and $\Delta\delta = 10^6 \cdot |\Delta f_{12}| / (\gamma B_0)$, it is the same relation as the form given by Sprinkhuizen et al. [6] (Eq. 2), which qmri uses:

$$
T[°C] = 193.35 - \frac{1.02 \times 10^8 \cdot |\Delta f_{12}|}{\gamma \cdot B_0}
$$

Where:

- $T$ is the temperature in degrees Celsius
- $\gamma$ is the gyromagnetic ratio for protons (42.58 MHz/T)
- $B_0$ is the main magnetic field strength (T)

The inverse relationship gives frequency from temperature:

$$
\Delta f_{12} = \frac{(193.35 - T) \cdot \gamma \cdot B_0}{1.02 \times 10^8}
$$

Limits of the calibration: Ammann et al. give no uncertainty for the coefficients (their ±0.5 K is agreement with Van Geet's results, not an uncertainty) and do not state the sample composition (neat or diluted glycol, or its water content). An independent calibration by Van Geet [8], $T = 466.0 - 1.694\,|\Delta\nu|$ with $\Delta\nu$ in Hz on a 60 MHz spectrometer over 310-410 K, does not state it either; taking the spectrometer as 60 MHz, it lies within about 0.3 K of Ammann over that range (our arithmetic). Ethylene glycol is hygroscopic, and we have no source for the effect of water content on the relation, so the error for a phantom whose glycol has taken up water is unknown.

### Temperature Uncertainty

The uncertainty in temperature from frequency uncertainty is:

$$
u(T) = \frac{1.02 \times 10^8 \cdot u(\Delta f_{12})}{\gamma \cdot B_0}
$$

Where $u(\Delta f_{12})$ is the uncertainty in the fitted frequency difference.

This is the **fit (statistical) component** only: a Type A evaluation of the noise in the fit [15, 2.3.2 and 4.2], not the combined standard uncertainty of the temperature [15, 2.3.4 and 7.2.1]. It excludes the uncertainty of the calibration relation (Ammann et al. give none), of the centre frequency $\gamma B_0$, partial volume and the glycol's water content. The bootstrap estimates below are the same component, and under model error they also contain the misfit without estimating the bias it causes.

### Fitting Methodology

The signal model is fitted to multi-echo magnitude data using nonlinear least squares with bounds:

1. Initial parameter estimates are based on the signal amplitude
2. The curve fitting optimises all six parameters simultaneously
3. The fitted frequency difference is converted to temperature
4. Fit quality is assessed using the coefficient of determination (R²)

For regionwise analysis with multiple voxels, bootstrap resampling can estimate parameter uncertainty by:

1. Repeatedly sampling voxels within a region with replacement
2. Fitting the mean signal of each sample
3. Computing 1.4826 × the median absolute deviation of the fitted temperatures, which is consistent for a normal standard deviation [12]

For a single signal, the uncertainty comes from a residual bootstrap over the fixed echo times: centred residuals are resampled with the design held fixed [9] (a linear-model result for p fixed and n large, which qmri applies to this nonlinear fit with n echoes and p = 6), after dividing each by $\sqrt{1 - h}$ for its leverage $h$ and centring, as in Fox and Weisberg [14] (after Davison and Hinkley's Algorithm 6.3). The wild option keeps each residual at its own echo, scaled by $1/\sqrt{1 - w}$, and multiplies it by a random sign [10, 11], which tolerates noise whose spread changes along the echo train but assumes it is symmetric.

Fox and Weisberg [14] caution that residual resampling does not carry model error into the resamples, and that case resampling "may be preferable" even with a fixed design. qmri does not resample cases (echoes), because the echo times are the sampling grid of a beat near its Nyquist frequency and resampling them admits aliases. Under model error the residual bootstrap therefore reports the misfit as spread: 3.8 to 11.5 times the real spread in the simulation in `scripts/thermometry_model_error.py`. Every resample is refitted from the single fit's parameters, so the bootstrap describes the noise within the branch of the beat that the single fit chose; it cannot show that the branch is wrong (with evenly spaced echoes, $\Delta f$ and $1/\Delta TE - \Delta f$ fit equally well).

### Comparison: PRF vs Multi-Echo Methods

| Aspect | PRF Shift | Multi-Echo Dual-Resonance |
|--------|-----------|---------------------------|
| **Signal type** | Phase difference images | Multi-echo magnitude images |
| **Sample type** | Aqueous tissue (water-based) | Ethylene glycol phantoms |
| **Physics** | Temperature-dependent chemical shift | Two-component resonance model |
| **Output** | Relative temperature change | Absolute temperature |
| **Primary use** | In-vivo thermal therapy monitoring | Phantom calibration/validation |
| **Computation** | Simple division | Nonlinear least-squares fitting |

## References

1. Rieke V, Butts Pauly K. MR thermometry. *Journal of Magnetic Resonance Imaging*. 2008;27(2):376-390.

2. Ishihara Y, Calderon A, Watanabe H, et al. A precise and fast temperature mapping using water proton chemical shift. *Magnetic Resonance in Medicine*. 1995;34(6):814-823.

3. De Poorter J, De Wagter C, De Deene Y, et al. Noninvasive MRI thermometry with the proton resonance frequency (PRF) method: in vivo results in human muscle. *Magnetic Resonance in Medicine*. 1995;33(1):74-81.

4. Quesson B, de Zwart JA, Moonen CT. Magnetic resonance temperature imaging for guidance of thermotherapy. *Journal of Magnetic Resonance Imaging*. 2000;12(4):525-533.

5. Denis de Senneville B, Quesson B, Moonen CT. Magnetic resonance temperature imaging. *International Journal of Hyperthermia*. 2005;21(6):515-531.

6. Sprinkhuizen SM, Bakker CJG, Bartels LW. Absolute MR thermometry using time-domain analysis of multi-gradient-echo magnitude images. *Magnetic Resonance in Medicine*. 2010;64:239-248. doi:10.1002/mrm.22429.

7. Ammann C, Meier P, Merbach AE. A simple multinuclear NMR thermometer. *Journal of Magnetic Resonance*. 1982;46:319-321. doi:10.1016/0022-2364(82)90147-0. It cites Raiford DS, Fisk CL, Becker ED, *Anal Chem* 1979;51:2050-2051, among earlier calibrations; that earlier calibration has not been checked here.

8. Van Geet AL. Calibration of the methanol and glycol nuclear magnetic resonance thermometers with a static thermistor probe. *Analytical Chemistry*. 1968;40(14):2227-2229. doi:10.1021/ac50158a064.

9. Freedman DA. Bootstrapping regression models. *Annals of Statistics*. 1981;9(6):1218-1228. doi:10.1214/aos/1176345638.

10. Wu CFJ. Jackknife, bootstrap and other resampling methods in regression analysis. *Annals of Statistics*. 1986;14(4):1261-1295. doi:10.1214/aos/1176350142.

11. Mammen E. Bootstrap and wild bootstrap for high dimensional linear models. *Annals of Statistics*. 1993;21(1):255-285. doi:10.1214/aos/1176349025. Names the wild bootstrap and proves its consistency for linear models with a random design (Theorem 1). qmri uses Rademacher (±1) weights, as used by Cameron AC, Gelbach JB, Miller DL, *Bootstrap-based improvements for inference with clustered errors*, NBER Technical Working Paper 344, 2007, doi:10.3386/t0344 (published in *Rev Econ Stat* 2008;90(3):414-427), not Mammen's two-point weights. ±1 weights already appear in Wu [10], §7(i).

12. Rousseeuw PJ, Croux C. Alternatives to the median absolute deviation. *Journal of the American Statistical Association*. 1993;88(424):1273-1283. doi:10.1080/01621459.1993.10476408.

13. Spees WM, Song S-K, Garbow JR, Neil JJ, Ackerman JJH. Use of ethylene glycol to evaluate gradient performance in gradient-intensive diffusion MR sequences. *Magnetic Resonance in Medicine*. 2012;68:319-324. doi:10.1002/mrm.23201.

14. Fox J, Weisberg S. Bootstrapping regression models in R. Appendix to *An R Companion to Applied Regression*, 3rd ed. 2018; §3.4.

15. JCGM 100:2008. *Evaluation of measurement data — Guide to the expression of uncertainty in measurement* (GUM).
