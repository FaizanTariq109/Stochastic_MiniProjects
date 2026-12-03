# Sources, terms and acquisition decisions

The repository distributes code and provenance metadata, not source datasets,
prepared data, model binaries or provider caches. Fetch the originals explicitly
and respect the linked provider terms. `configs/datasets.json` contains reference
URLs, timestamps, SHA256, file sizes, schemas and source labels from the verified
selection. The full local audit is generated under ignored `reports/data_audit.*`.

## F1 observed race timing

[TracingInsights 2024 archive](https://github.com/TracingInsights-Archive/2024)
exports [FastF1](https://docs.fastf1.dev/core.html) lap timing. Five race sessions:
Bahrain, Spain, Hungary, Italy and Abu Dhabi, 2024. The exporter field mapping
was inspected for timing, compound, tyre age, track status, accuracy, pit and
rain flags. Archive/code licensing does not remove underlying Formula 1 timing
rights. No raw timing or cached feeds are distributed here.

Primary FastF1 Session.load and its timing mirror failed for the selected
Bahrain session with SessionNotAvailableError/DataNotLoadedError. The documented
archive fallback is therefore the default; `--f1-source fastf1` explicitly retries
the primary. Weather fields other than rainfall are retained locally for audit,
not used as additional measured model features without unit verification.

## Airport observed numeric samples

Li, Gao, Xu and Zhou, [Mendeley Data, DOI 10.17632/rz28jnyg9v.2](https://data.mendeley.com/datasets/rz28jnyg9v/2),
**CC BY-NC 3.0**. Only the workbook explicitly labelled collected real data from
Shenyang Taoxian International Airport is used. The separate simulation workbook
is excluded. Its four sheets contain numeric arrival intervals and service-time
samples without verified units, session clocks or stage definitions.

The preferred [Janssen et al. airport checkpoint dataset](https://doi.org/10.4121/uuid:6246e6a6-d149-420f-a6a4-7afd08f154b5)
had matching CC BY 4.0 metadata accessible through Figshare, but its workbook
and README file downloads returned HTTP 504 and the repository host refused
connections. Thus the approved Mendeley fallback supplies observed interval
shape; seconds-per-native-unit and per-resource service rate are explicit
assumptions. No measured waiting-time/staffing validation is claimed.

## Lahore CAMS estimates

Kulkarni and Tawade, [Zenodo DOI 10.5281/zenodo.18673725](https://zenodo.org/records/18673725),
**CC0** archive; original file `lahore-pk-1172451.zip`. The source description
identifies [Open-Meteo CAMS global estimates](https://open-meteo.com/en/docs/air-quality-api).
Retain that provider attribution. These are modelled fields, not ground monitor
measurements. Native daily-indexed PM2.5 concentration is in µg/m³; aggregation,
timezone and hourly completeness are unspecified. Asia/Karachi localization is
an explicit date-display convention. Three initial missing values are excluded.

Measured-source attempts: OpenAQ v3 location 8664 returned HTTP 401 requiring an
API key; no working EPA historical Lahore station CSV was obtained; the measured
backup workbook labelled AQI did not establish concentration conversion. No AQI
values were silently treated as PM2.5. The modelled fallback remains labelled on
every relevant analysis. Do not combine it with future measured data silently.

## NASA observed Kepler flux

Public [MAST Kepler mission data](https://archive.stsci.edu/missions-and-data/kepler),
target Kepler-17 / KIC 10619192, long-cadence Q5 release 25. Downloaded FITS
`kplr010619192-2010174085026_llc.fits` preserves PDCSAP flux/errors, quality flags,
BKJD reference 2454833 and TDB time standard. Acknowledge Kepler and MAST.

Period, epoch and duration come from one consistent default Désert et al. 2011
solution in the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-17).
Its `pl_tsystemref` explicitly says BJD-UTC; Astropy converts the epoch to TDB
(+66.183548 seconds) before subtracting the FITS reference. The original reference
and time-standard confirmation are preserved locally. No live IERS query occurs.
The known ephemeris informs the transit mask, so this is not a discovery claim.

## Recovery

If public downloads become unavailable, consult their original landing pages
and place genuine originals at the documented paths. Manual registration needs
an existing workspace-local file, original source URL and verified terms.
Changed checksums/schemas require inspection before preparation. Never replace
observations with simulations or guess unknown stage/unit definitions.
