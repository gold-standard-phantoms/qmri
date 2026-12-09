# Relaxometry Equations

This document describes the mathematical models used for T1 and T2 relaxometry in quantitative MRI.

## T1 Relaxometry

### Inversion Recovery

The inversion recovery (IR) sequence is the gold standard for T1 measurement. Following a 180° inversion pulse, the longitudinal magnetisation recovers according to:

$$
S(TI) = \left| M_0 \left( 1 - 2\alpha \exp\left(-\frac{TI}{T_1}\right) + \exp\left(-\frac{TR}{T_1}\right) \right) \right|
$$

Where:

- $S(TI)$ is the measured signal at inversion time $TI$
- $M_0$ is the equilibrium magnetisation (proportional to proton density)
- $\alpha$ is the inversion efficiency (ideally 1.0 for perfect 180° pulse)
- $TI$ is the inversion time (ms)
- $TR$ is the repetition time (ms)
- $T_1$ is the longitudinal relaxation time (ms)

The absolute value accounts for magnitude imaging, which cannot distinguish positive and negative magnetisation.

#### Simplified Form (Long TR)

When $TR \gg T_1$ (typically $TR > 5T_1$), the $\exp(-TR/T_1)$ term becomes negligible:

$$
S(TI) \approx \left| M_0 \left( 1 - 2\alpha \exp\left(-\frac{TI}{T_1}\right) \right) \right|
$$

#### Null Point

The inversion time at which the signal crosses zero (null point) is:

$$
TI_{\text{null}} = T_1 \ln\left(\frac{2\alpha}{1 + \exp(-TR/T_1)}\right)
$$

For long TR: $TI_{\text{null}} \approx T_1 \ln(2\alpha) \approx 0.693 \cdot T_1$ (when $\alpha = 1$).

### Variable TR (VTR) Method

The variable TR method measures T1 by acquiring spoiled gradient echo images at multiple repetition times with fixed flip angle:

$$
S(TR) = M_0 \sin(\theta) \frac{1 - \exp(-TR/T_1)}{1 - \cos(\theta)\exp(-TR/T_1)}
$$

Where:

- $\theta$ is the flip angle

For small flip angles or when $TR \gg T_1$, this simplifies to:

$$
S(TR) \approx M_0 \left( 1 - \exp\left(-\frac{TR}{T_1}\right) \right)
$$

#### Linearisation for VTR

The simplified VTR equation can be linearised as:

$$
\ln(M_0 - S(TR)) = \ln(M_0) - \frac{TR}{T_1}
$$

Or rearranged as:

$$
\frac{S(TR)}{1 - \exp(-TR/T_1)} = M_0
$$

### Variable Flip Angle (VFA) Method

Spoiled gradient echo images at a fixed TR and several flip angles (DESPOT1; Deoni et al. 2003). The steady-state
signal is the Ernst equation, with the flip angle actually achieved, $\kappa\theta$, in place of the nominal one:

$$
S(\theta) = M_0 \sin(\kappa\theta) \frac{1 - E_1}{1 - E_1 \cos(\kappa\theta)}, \qquad E_1 = \exp(-TR/T_1)
$$

$\kappa$ is the relative transmit field (B1), the flip angle achieved divided by the nominal one; writing
$\alpha = \kappa\theta$ follows Helms et al. (2011, Eq. 22). $M_0$ absorbs the receive gain and the T2* decay at the echo
time, which are the same for every flip angle.

It can be linearised (Deoni et al. 2003, Eqs. 2–3):

$$
\frac{S(\theta)}{\sin(\kappa\theta)} = E_1 \frac{S(\theta)}{\tan(\kappa\theta)} + M_0(1 - E_1),
\qquad T_1 = -\frac{TR}{\ln(E_1)}
$$

`qmri.relaxometry.t1.fit_vfa` fits the non-linear model by least squares, as Keenan et al. (2021) did (model Eq. 4,
objective Eq. 5). Keenan's fit started from a grid search; `fit_vfa` starts from the linear estimate above. The linear
estimate alone (`method="linear"`) is biased at low SNR: Stikov et al. (2015) note that the linearisation "produces a
noise bias, especially in the low SNR regime". In our simulations (angles 2/5/10/16°, TR 25 ms) it read T1 = 300 ms about
60 % high at an SNR of 20, where the non-linear fit is unbiased. Use it as an initialiser, not as a result.

Voxels where the fit fails, or where the signal is missing, constant or not finite, return T1 = 0 and M0 = 0, as the
other T1 fits do. So does any voxel whose T1 reaches `max_t1`. `r_squared` is returned for every voxel.

#### Transmit field (B1)

VFA T1 is very sensitive to the flip angle. In the small-angle limit with $TR \ll T_1$, data acquired at $\kappa\theta$
but fitted with the nominal $\theta$ give

$$
T_{1,\text{apparent}} = \kappa^2 \, T_1
$$

which is Helms et al. (2011, Eq. 23), $T_{1,\text{app}} \approx T_1 f(x)^2$. A 10 % under-rotation ($\kappa = 0.9$) lowers
T1 by about 19 %, and a 20 % under-rotation by about 36 %. Keenan et al. (2021) give the same rule of thumb: a 10 %
under-rotation offsets T1 by "approximately 20 %". Boudreau et al. (2017) report that for TR 15 ms and 3°/20°, nominal
angles that are 1/5/10/20 % too low (so $\kappa = 1/(1 - x)$) overestimate T1 by 2/11/24/57 %, which is the same
$\kappa^2$ law. Keenan et al. also saw VFA bias that varied with position in the ISMRM/NIST system phantom, which they
suspected was due to B1 inhomogeneity and slice profile (they had no B1 maps). Pass a B1 map as `b1=` to correct for
it. Bliesener et al. (2019) found vendor B1 maps "within 30% agreement with the reference double angle method", so
B1-corrected VFA T1 is still best reported as an apparent T1.

#### Choosing the flip angles

`t1.optimal_flip_angles(t1, tr)` returns the two angles that maximise T1 precision for an expected T1: both signals at
0.71 of the Ernst-angle signal (Deoni et al. 2003, Eq. 11). It reproduces Deoni's Fig. 1a (TR 800 ms, T1 1 s: 28.8° and
111.9°, against the paper's 29° and 112°). For TR 5 ms it gives 2.4° and 13.7°; Deoni's Fig. 1b gives 3° and 13°,
found by a numerical search of their precision measure rather than from Eq. 11. Deoni also found that repeating the
optimal pair improves precision more per unit time than adding angles.

Two angles fit the model exactly, so the fit residual cannot reveal a biased signal. Helms et al. (2011) identify such
bias from the linear display of more points; acquire more than two angles when the result will be checked against a
reference.

#### Assumptions

- **Perfect RF and gradient spoiling.** This is the assumption most often broken. Vendor default RF phase increments are
  GE 115.4° and Philips 150° (Yarnykh 2010) and Siemens 50° (Helms et al. 2011). Yarnykh (2010) reports that the Philips
  default "results in a considerable overestimation of measured T1". In his phantom measurements with weak spoiling
  (Fig. 4; T1/T2 784/662 ms) apparent T1 was between about 5 % and 28 % high depending on the increment, TR and the
  largest angle (our reading of the figure). Preibisch & Deichmann (2009) found apparent T1 "systematically too long" at
  50°: 1173 ms against an inversion-recovery reference of 1047 ms in their phantom after B1 correction (+12 %). Their
  correction (Eqs. 6–8) holds only for their protocol. Long-T2 samples such as phantom vials are the most affected:
  Yarnykh (2010) notes that a shorter T2 "reduces T1 measurement variability". Neither the fit nor B1 correction removes
  this bias. Strong spoiling makes it small: Yarnykh (2010) derived errors below 2 % for TR 15–20 ms, a spoiler area of
  280–450 mT·ms/m and a 169° increment, simulated for brain tissues. Otherwise report the result as an apparent T1.
- **The same receive gain, TR and TE in every flip-angle image.** Keenan et al. (2021, Table 3) instruct: "Ensure gain
  settings do not vary between series, i.e., use Manual Prescan". Check that "minimum" TR or TE has not changed between
  series. Philips images must be compared as floating-point values (Chenevert et al. 2014).
- **A uniform excitation profile.** With slice-selective 2D excitation the signal comes from a distribution of flip
  angles across the slice (Helms et al. 2011, Experiment 2), which biases T1; 3D acquisitions read from the central
  partitions avoid most of it.

## T2 Relaxometry

### Mono-exponential T2 Decay

The transverse magnetisation decays exponentially following excitation:

$$
S(TE) = A \exp\left(-\frac{TE}{T_2}\right) + C
$$

Where:

- $S(TE)$ is the measured signal at echo time $TE$
- $A$ is the signal amplitude at $TE = 0$
- $TE$ is the echo time (ms)
- $T_2$ is the transverse relaxation time (ms)
- $C$ is an optional baseline offset (noise floor)

#### Two-Parameter Model (No Offset)

When the baseline offset is negligible:

$$
S(TE) = S_0 \exp\left(-\frac{TE}{T_2}\right)
$$

This can be linearised by taking the natural logarithm:

$$
\ln(S(TE)) = \ln(S_0) - \frac{TE}{T_2}
$$

### Multi-echo Spin Echo

For a Carr-Purcell-Meiboom-Gill (CPMG) sequence with $n$ echoes:

$$
S(n \cdot \tau) = S_0 \exp\left(-\frac{n \cdot \tau}{T_2}\right)
$$

Where $\tau$ is the inter-echo spacing.

#### Stimulated Echo Contamination

In practice, imperfect refocusing pulses lead to stimulated echo contamination, which can be modelled as:

$$
S(TE) = A \exp\left(-\frac{TE}{T_2}\right) + B \exp\left(-\frac{TE}{T_1}\right)
$$

### T2* Decay

For gradient echo sequences, the observed decay includes contributions from field inhomogeneities:

$$
S(TE) = S_0 \exp\left(-\frac{TE}{T_2^*}\right)
$$

Where:

$$
\frac{1}{T_2^*} = \frac{1}{T_2} + \frac{1}{T_2'}
$$

And $T_2'$ represents the reversible dephasing due to macroscopic field inhomogeneities.

## Fitting Considerations

### Weighted Least Squares

For both T1 and T2 fitting, weighted least squares can improve estimates by accounting for the signal-dependent noise:

$$
w_i = S_i^2
$$

### Non-linear Fitting

When linearisation is not possible (e.g., IR with unknown $\alpha$), non-linear least squares minimises:

$$
\chi^2 = \sum_{i=1}^{n} \left( S_i - S_{\text{model}}(t_i; \boldsymbol{\theta}) \right)^2
$$

Where $\boldsymbol{\theta}$ represents the model parameters.

### Goodness of Fit

The coefficient of determination $R^2$ and root mean square error (RMSE) quantify fit quality:

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}(S_i - \hat{S}_i)^2}{\sum_{i=1}^{n}(S_i - \bar{S})^2}
$$

$$
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(S_i - \hat{S}_i)^2}
$$

## References

1. Deoni SCL, Peters TM, Rutt BK. High-resolution T1 and T2 mapping of the brain in a clinically acceptable time with DESPOT1 and DESPOT2. *Magnetic Resonance in Medicine*. 2005;53(1):237-241.

2. Barral JK, Gudmundson E, Stikov N, et al. A robust methodology for in vivo T1 mapping. *Magnetic Resonance in Medicine*. 2010;64(4):1057-1067.

3. Poon CS, Henkelman RM. Practical T2 quantitation for clinical applications. *Journal of Magnetic Resonance Imaging*. 1992;2(5):541-553.

4. Look DC, Locker DR. Time saving in measurement of NMR and EPR relaxation times. *Review of Scientific Instruments*. 1970;41(2):250-251.

5. Deoni SCL, Rutt BK, Peters TM. Rapid combined T1 and T2 mapping using gradient recalled acquisition in the steady state. *Magnetic Resonance in Medicine*. 2003;49(3):515-526.

6. Helms G, Dathe H, Weiskopf N, Dechent P. Identification of signal bias in the variable flip angle method by linear display of the algebraic Ernst equation. *Magnetic Resonance in Medicine*. 2011;66(3):669-677.

7. Keenan KE, Gimbutas Z, Dienstfrey A, et al. Multi-site, multi-platform comparison of MRI T1 measurement using the system phantom. *PLoS One*. 2021;16(6):e0252966.

8. Boudreau M, Tardif CL, Stikov N, Sled JG, Lee W, Pike GB. B1 mapping for bias-correction in quantitative T1 imaging of the brain at 3T using standard pulse sequences. *Journal of Magnetic Resonance Imaging*. 2017;46(6):1673-1682.

9. Stikov N, Boudreau M, Levesque IR, Tardif CL, Barral JK, Pike GB. On the accuracy of T1 mapping: searching for common ground. *Magnetic Resonance in Medicine*. 2015;73(2):514-522.

10. Yarnykh VL. Optimal radiofrequency and gradient spoiling for improved accuracy of T1 and B1 measurements using fast steady-state techniques. *Magnetic Resonance in Medicine*. 2010;63(6):1610-1626.

11. Preibisch C, Deichmann R. Influence of RF spoiling on the stability and accuracy of T1 mapping based on spoiled FLASH with varying flip angles. *Magnetic Resonance in Medicine*. 2009;61(1):125-135.

12. Chenevert TL, Malyarenko DI, Newitt D, et al. Errors in quantitative image analysis due to platform-dependent image scaling. *Translational Oncology*. 2014;7(1):65-71.

13. Bliesener Y, Zhong X, Guo Y, et al. Radiofrequency transmit calibration: a multi-center evaluation of vendor-provided radiofrequency transmit mapping methods. *Medical Physics*. 2019;46(6):2629-2637.
