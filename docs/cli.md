# CLI Reference

The `qmri-cli` package provides a command-line interface for quantitative MRI analysis. It wraps the core `qmri` library functionality in a convenient CLI using [Click](https://click.palletsprojects.com/) and [Rich](https://rich.readthedocs.io/) for formatted output.

## Installation

```bash
pip install qmri-cli
```

This will install the `qmri` command along with the core `qmri`, `qmri-io` and
`qmri-pipelines` packages.

## Global Options

All commands support the following global options:

| Option | Description |
|--------|-------------|
| `-v`, `--verbose` | Enable verbose output with additional information |
| `-q`, `--quiet` | Suppress non-essential output |
| `-d`, `--output-dir PATH` | Default output directory for generated files |
| `--version` | Show version information |
| `--help` | Show help message |

## Commands

### `qmri info`

Display information about qmri and available commands.

```bash
qmri info
```

Shows version information for installed packages and a summary of available commands.

---

## Diffusion Commands

### `qmri diffusion adc`

Fit Apparent Diffusion Coefficient (ADC) from diffusion-weighted imaging (DWI) data.

```bash
qmri diffusion adc INPUT_NIFTI BVALUES_FILE -o OUTPUT [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT_NIFTI` | Path to the 4D diffusion-weighted NIfTI file |
| `BVALUES_FILE` | Text file containing b-values (one per line or space-separated) |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `-o`, `--output` | PATH | *Required* | Output path for the ADC map (NIfTI format) |
| `--method` | `lls` / `wlls` / `iwlls` | `iwlls` | Fitting method |
| `--mask` | PATH | None | Optional mask file (NIfTI). Only voxels where mask > 0 will be processed |
| `--b0-threshold` | FLOAT | 50.0 | Maximum b-value to consider as b=0 (s/mm^2) |
| `--save-s0` / `--no-save-s0` | FLAG | False | Also save the S0 (baseline signal) map |
| `--save-r2` / `--no-save-r2` | FLAG | False | Also save the R-squared quality map |

#### Fitting Methods

- **lls** (Linear Least Squares): Fastest method. Linearises the mono-exponential model using logarithm. Less accurate for low SNR.
- **wlls** (Weighted Linear Least Squares): Applies signal-dependent weights to improve accuracy over LLS.
- **iwlls** (Iterative Weighted Linear Least Squares): Iteratively refines weights for best accuracy. Default and recommended.

#### Output

- ADC map in units of mm^2/s
- Optionally S0 map (baseline signal intensity)
- Optionally R^2 map (coefficient of determination)

#### Examples

```bash
# Basic ADC fitting with default IWLLS method
qmri diffusion adc dwi.nii.gz bvalues.txt -o adc.nii.gz

# Use linear least squares (faster but less accurate)
qmri diffusion adc dwi.nii.gz bvalues.txt --method lls -o adc.nii.gz

# Apply a brain mask and save quality metrics
qmri diffusion adc dwi.nii.gz bvalues.txt --mask brain.nii.gz \
    --save-s0 --save-r2 -o adc.nii.gz

# Verbose output
qmri -v diffusion adc dwi.nii.gz bvalues.txt -o adc.nii.gz
```

---

## Relaxometry Commands

### `qmri relaxometry t1`

Fit T1 relaxation time from inversion recovery (IR), variable TR (VTR) or variable flip angle (VFA) data.

```bash
qmri relaxometry t1 INPUT_NIFTI --ti "TIMES" -o OUTPUT [OPTIONS]
qmri relaxometry t1 INPUT_NIFTI --method vfa --fa "ANGLES" --tr TR -o OUTPUT [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT_NIFTI` | Path to the 4D NIfTI file with multiple TI, TR or flip angle volumes |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--ti` | STRING | None | Inversion times (IR) or repetition times (VTR) in ms, comma/space separated; required for `ir`, `ir_classical`, `vtr` |
| `--fa` | STRING | None | Nominal flip angles in degrees, comma/space separated; required for `vfa` |
| `-o`, `--output` | PATH | *Required* | Output path for the T1 map (NIfTI format) |
| `--method` | `ir` / `ir_classical` / `vtr` / `vfa` | `ir` | Fitting method |
| `--tr` | FLOAT | None | Repetition time in milliseconds (required for `ir`, `ir_classical`, `vfa`) |
| `--b1` | PATH | None | `vfa` only: B1 map (NIfTI, input grid) of achieved / nominal flip angle |
| `--b1-scale` | FLOAT | 1.0 | Multiply the B1 map by this to get achieved / nominal (e.g. `0.01` for a map in percent); a median B1 outside 0.5–1.5 prints a units warning |
| `--mask` | PATH | None | Optional mask file (NIfTI) |
| `--max-t1` | FLOAT | 20000.0 | Maximum valid T1 value in milliseconds |
| `--save-s0` / `--no-save-s0` | FLAG | False | Also save the S0 (signal amplitude) map |

#### Fitting Methods

- **ir**: Inversion recovery with general model (accounts for finite TR)
- **ir_classical**: Classical IR model assuming TR >> T1
- **vtr**: Variable TR method for spoiled gradient echo sequences
- **vfa**: Variable flip angle (DESPOT1) for spoiled gradient echo at fixed TR; non-linear fit from a linear DESPOT1 start. Without `--b1`, T1 is scaled by the square of the ratio of achieved to nominal flip angle (a 10 % under-rotation reads about 19 % low), and incomplete RF spoiling adds a further bias (see [Relaxometry equations](equations/relaxometry.md)), so treat the result as an apparent T1

#### Output

- T1 map in units of milliseconds

#### Examples

```bash
# T1 mapping with inversion recovery (general model)
qmri relaxometry t1 ir_data.nii.gz --ti "100,500,1000,2000" \
    --tr 5000 -o t1.nii.gz

# T1 mapping with classical IR model (assumes TR >> T1)
qmri relaxometry t1 ir_data.nii.gz --ti "100,500,1000,2000" \
    --method ir_classical -o t1.nii.gz

# T1 mapping with variable TR method
qmri relaxometry t1 vtr_data.nii.gz --ti "500,1000,2000,4000" \
    --method vtr -o t1.nii.gz

# T1 mapping with variable flip angle, B1 map stored in percent
qmri relaxometry t1 vfa_data.nii.gz --method vfa --fa "2,5,10,16" \
    --tr 25 --b1 b1_percent.nii.gz --b1-scale 0.01 -o t1.nii.gz
```

---

### `qmri relaxometry t2`

Fit T2 relaxation time from multi-echo spin echo data.

```bash
qmri relaxometry t2 INPUT_NIFTI --te "TIMES" -o OUTPUT [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT_NIFTI` | Path to the 4D NIfTI file with multiple echo volumes |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--te` | STRING | *Required* | Echo times in milliseconds (comma/space separated) |
| `-o`, `--output` | PATH | *Required* | Output path for the T2 map (NIfTI format) |
| `--method` | `full` / `reduced` | `full` | Model type |
| `--mask` | PATH | None | Optional mask file (NIfTI) |
| `--skip-echoes` | INT | 1 | Number of initial echoes to skip |
| `--max-t2` | FLOAT | 5000.0 | Maximum valid T2 value in milliseconds |
| `--save-amplitude` / `--no-save-amplitude` | FLAG | False | Also save the signal amplitude map |

#### Model Types

- **full**: Includes an offset term to account for noise floor and stimulated echoes
- **reduced**: Simple mono-exponential decay without offset

#### Output

- T2 map in units of milliseconds

#### Examples

```bash
# T2 mapping with full model (includes offset term)
qmri relaxometry t2 mese_data.nii.gz --te "10,20,40,80,160" -o t2.nii.gz

# T2 mapping without skipping first echo
qmri relaxometry t2 mese_data.nii.gz --te "10,20,40,80" \
    --skip-echoes 0 -o t2.nii.gz

# Use reduced model (no offset term)
qmri relaxometry t2 mese_data.nii.gz --te "10,20,40,80" \
    --method reduced -o t2.nii.gz
```

---

## Thermometry Commands

### `qmri thermometry multiecho`

Estimate absolute temperature from multi-echo magnitude data using the
dual-resonance (ethylene glycol) model, driven by a segmentation. This command
wraps the [`qmri.pipelines.thermometry`](api/pipelines.md) pipeline.

```bash
qmri thermometry multiecho INPUT_NIFTI... -e ECHO_TIMES -s SEGMENTATION -o OUTPUT_DIR [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT_NIFTI...` | One or more 4D multi-echo magnitude NIfTI files (echo dimension last). Echoes from all images are concatenated and sorted by echo time before fitting. |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `-s`, `--segmentation` | PATH | *Required* | Segmentation/label-map NIfTI (3D). Label `0` is treated as background. |
| `-e`, `--echo-times` | PATH | *Required* | Echo-time text file in **seconds**, one per multi-echo image, in the same order. May be passed multiple times. |
| `--method` | `regionwise` / `voxelwise` / `regionwise_bootstrap` | `regionwise` | Analysis method. |
| `--n-bootstrap` | INT | 100 | Number of bootstrap iterations (`regionwise_bootstrap` only). |
| `--df-init` | `multistart` / `fixed` / `lombscargle` | `multistart` | Frequency starting-value strategy for the fit (see below). |
| `-b`, `--field-strength` | FLOAT | None | Actual magnetic field strength in Tesla (ImagingFrequency / γ), not the nominal one. Prefer `--imaging-frequency`. Overrides JSON sidecar detection. |
| `--imaging-frequency` | FLOAT | None | Scanner centre frequency in MHz (DICOM `ImagingFrequency`). Takes precedence over `--field-strength` and the sidecar. |
| `--plausible-range` | LOW HIGH | 0 to 143 °C (273–416 K) | Temperatures (°C) the phantom can plausibly be at; the fit is bounded to them. The default is the calibration's validity range, not a prior for a phantom: pass a site range. |
| `--no-plausible-range` | flag | off | Bound the fit only to the band the echo times can identify. |
| `--expected-temperature` | FLOAT | None | Expected phantom temperature (°C), used only to choose between the two candidates of an ambiguous fit. |
| `-o`, `--output-dir` | PATH | Directory of the first input image | Output directory. |
| `--output-prefix` | STRING | Stem of the first input image | Output filename prefix. |

#### Analysis Methods

- **regionwise**: Fit the mean signal within each labelled region once and assign
  the resulting temperature to every voxel in the region. Fastest; uncertainty
  comes from the fitted frequency-difference covariance.
- **voxelwise**: Fit each voxel independently; the region summary is an
  inverse-variance weighted mean of the voxel temperatures.
- **regionwise_bootstrap**: Fit the mean signal within each region once and
  report that temperature. For the uncertainty, resample region voxels with
  replacement, refit each sample's mean signal from the single fit's parameters,
  and report 1.4826 × the median absolute deviation (a robust standard
  deviation) over samples passing the R² threshold.

#### Frequency Starting Values (`--df-init`)

The fit must be seeded with a starting value for the frequency difference Δf.
The dual-resonance magnitude signal has local minima spaced roughly one over the
echo-train span apart, so a poor seed can converge to the wrong frequency alias
(a cold ~10 °C phantom can be mis-fitted as ~185 °C on aliasing-prone echo-time
grids).

- **multistart** (default): fit from both a fixed default and a data-driven
  Lomb-Scargle estimate, keeping the higher-R² result. Most robust.
- **fixed**: a single fit from the fixed default. Cheapest; adequate for
  well-conditioned acquisitions but can alias on cold phantoms.
- **lombscargle**: a single fit seeded from the Lomb-Scargle estimate.

On the bundled phantom data all three agree to within ~0.3 °C; `multistart` is
the default as cheap insurance against the aliasing failure on other protocols.

#### Aliasing Near the Nyquist Frequency

With evenly spaced echoes a beat at Δf and one at 1/ΔTE − Δf fit the magnitude
data equally well. The command bounds the fit to the beat frequencies of
273–416 K (about 0 to 143 °C), the range for which Ammann et al. (1982) give
the ethylene glycol calibration, and each region in the JSON report carries
`alias_ambiguous` and `alias_temperature`. `alias_ambiguous` is `true` when the
competing alias cannot be excluded, for example a phantom below about 8 °C on a
2.16 ms echo train at 123.2 MHz; `alias_temperature` is the other candidate.

Proposed behaviour (for team review): if both candidates lie in the plausible
range and no `--expected-temperature` is given, the region gets no temperature
(NaN in the map and the report) and the command prints a warning with both
candidates. `--expected-temperature` reports the nearer candidate; a
`--plausible-range` that excludes the alias reports the fitted one. With the
default range, protocols whose band straddles a fold inside it (for example a
single 2.5 ms train at 123.2 MHz) flag every room-temperature result, so pass a
site range. A region whose fit ends at a bound of the range, or whose R² is
below the threshold, is also flagged and warned. See the
[user guide](user-guide/thermometry.md#aliasing-near-the-nyquist-frequency).

#### Field Strength Detection

The temperature calibration is specific to ethylene glycol and depends on the
scanner centre frequency $f_0 = \gamma B_0$. It is taken from
`--imaging-frequency` if given, else from `--field-strength`, else from a JSON
sidecar next to the first input image: its `ImagingFrequency` (used directly)
or, failing that, its `MagneticFieldStrength`.

`ImagingFrequency` is the scanner's actual centre frequency and is preferred.
`MagneticFieldStrength`, and a `--field-strength` of 3.0, are usually the nominal
field: a Siemens "3 T" scanner runs at about 2.89 T (about 123.2 MHz), and on one
UK Biobank data set the nominal 3.0 T read ethylene glycol about 6 °C warm.

The ± uncertainty is the fit (statistical) component only. It excludes the
uncertainty of the calibration relation, the centre frequency, partial volume and
the glycol's water content, so it is not the uncertainty of the phantom
temperature (see the [thermometry user guide](user-guide/thermometry.md)).

#### Output

- A temperature-map NIfTI (°C) co-located with the segmentation.
- A JSON report with per-region temperatures, uncertainties, fit parameters, the
  alias check (`alias_ambiguous`, `alias_temperature`, `candidate_temperatures`,
  `ambiguity_resolution`), the range and fit flags (`df_at_bound`,
  `r_squared_below_threshold`, `flagged`) and a top-level `flagged_regions`.

#### Examples

```bash
# Single multi-echo image, region-wise fit, B0 from JSON sidecar
qmri thermometry multiecho echoes.nii.gz -e echo_times.txt \
    -s labels.nii.gz -o results/

# Two echo blocks, bootstrap uncertainty, explicit centre frequency and site range
qmri thermometry multiecho block1.nii.gz block2.nii.gz \
    -e te1.txt -e te2.txt -s labels.nii.gz \
    --method regionwise_bootstrap --n-bootstrap 200 \
    --imaging-frequency 123.2 --plausible-range 15 30 -o results/
```

---

## Perfusion Commands

### `qmri perfusion asl`

Quantify cerebral blood flow (CBF) from an arterial spin labelling (ASL) image
using the White Paper consensus equations. This command wraps the
[`qmri.pipelines.perfusion`](api/pipelines.md) pipeline.

```bash
qmri perfusion asl ASL_NIFTI [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `ASL_NIFTI` | A 4D ASL NIfTI containing control/label (and optionally M0) volumes. |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--asl-context` | STRING | From `*_aslcontext.tsv` or sidecar | Comma-separated per-volume labels, e.g. `m0scan,control,label`. |
| `--m0` | PATH | From `m0scan` volumes | Separate M0 NIfTI. |
| `--label-type` | `pcasl` / `casl` / `pasl` | From sidecar | ASL labelling type. |
| `--post-label-delay` | FLOAT | From sidecar | Post-label delay (s) for pCASL/CASL, or inversion time (s) for PASL. |
| `--label-duration` | FLOAT | From sidecar | Label duration (s); pCASL/CASL only. |
| `--bolus-duration` | FLOAT | From sidecar | Bolus duration TI1 (s); PASL only. |
| `--label-efficiency` | FLOAT | 0.85 (pCASL/CASL), 0.98 (PASL) | Labelling efficiency. |
| `--t1-blood` | FLOAT | 1.35 s at 1.5 T, 1.65 s otherwise | T1 of arterial blood (s). |
| `--partition-coefficient` | FLOAT | 0.9 | Blood-brain partition coefficient (ml/g). |
| `-b`, `--field-strength` | FLOAT | None | Field strength (T), used to pick a default T1 of blood. |
| `-o`, `--output-dir` | PATH | Directory of the ASL image | Output directory. |
| `--output-prefix` | STRING | Stem of the ASL image | Output filename prefix. |

#### Parameter Resolution

Labelling parameters are resolved with the precedence
**command-line option > JSON sidecar > default**. Sidecar keys follow BIDS
(`ArterialSpinLabelingType`, `PostLabelingDelay`, `LabelingDuration`,
`BolusCutOffDelayTime`, `LabelingEfficiency`, `BloodBrainPartitionCoefficient`,
`T1ArterialBlood`, `MagneticFieldStrength`). The per-volume context is read from
a sibling `*_aslcontext.tsv` file or the sidecar when `--asl-context` is omitted.

#### Output

- A CBF map NIfTI (ml/100g/min) co-located with the input.
- A JSON report with the resolved quantification parameters and summary statistics.

#### Examples

```bash
# pCASL with explicit parameters and context
qmri perfusion asl asl.nii.gz --label-type pcasl \
    --post-label-delay 1.8 --label-duration 1.8 \
    --asl-context m0scan,control,label -o results/

# Parameters and context read from the BIDS sidecar / aslcontext.tsv
qmri perfusion asl sub-01_asl.nii.gz -o results/

# PASL with a separate M0 image
qmri perfusion asl asl.nii.gz --m0 m0.nii.gz --label-type pasl \
    --post-label-delay 1.8 --bolus-duration 0.8 -o results/
```

---

## Transfer Commands

### `qmri transfer mtr`

Calculate a magnetisation transfer ratio (MTR) map from images acquired with and
without bound-pool saturation. This command wraps the
[`qmri.pipelines.transfer`](api/pipelines.md) pipeline.

```bash
qmri transfer mtr SATURATED [OPTIONS]
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `SATURATED` | The image acquired with bound-pool saturation. In combined mode, a 4D file whose last axis holds two volumes ordered `[unsaturated, saturated]`. |

#### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `-u`, `--unsaturated` | PATH | None | Image without bound-pool saturation. Omit to use combined mode. |
| `-o`, `--output-dir` | PATH | Directory of the `SATURATED` image | Output directory. |
| `--output-prefix` | STRING | Stem of the `SATURATED` image | Output filename prefix. |

#### Input Modes

- **Separate** (`--unsaturated` given): two individual NIfTI images of the same
  shape and affine.
- **Combined** (`--unsaturated` omitted): a single 4D NIfTI whose last axis holds
  two volumes ordered `[unsaturated, saturated]`.

#### Output

- An MTR map NIfTI in percentage units (pu), co-located with the input.
- A JSON report with summary statistics over the valid voxels.

#### Examples

```bash
# Separate saturated and unsaturated images
qmri transfer mtr sat.nii.gz -u nosat.nii.gz -o results/

# A single 4D file ordered [unsaturated, saturated]
qmri transfer mtr mt.nii.gz -o results/
```

---

## Common Usage Patterns

### Processing with Masks

Using a mask significantly speeds up processing by only fitting voxels of interest:

```bash
# Create a brain mask first (using FSL or similar)
bet dwi_b0.nii.gz brain -m

# Use the mask for fitting
qmri diffusion adc dwi.nii.gz bvalues.txt --mask brain_mask.nii.gz -o adc.nii.gz
```

### Batch Processing

For processing multiple subjects, combine with shell loops:

```bash
for subj in sub-01 sub-02 sub-03; do
    qmri diffusion adc ${subj}/dwi.nii.gz ${subj}/bvalues.txt \
        -o ${subj}/adc.nii.gz
done
```

### Quality Control

Save R-squared maps to assess fit quality:

```bash
qmri diffusion adc dwi.nii.gz bvalues.txt --save-r2 -o adc.nii.gz
# Creates: adc.nii.gz, adc_r2.nii.gz
```

### Verbose Output

Use verbose mode for debugging and detailed information:

```bash
qmri -v diffusion adc dwi.nii.gz bvalues.txt -o adc.nii.gz
```
