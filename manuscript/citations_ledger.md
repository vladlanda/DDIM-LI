# Citation Ledger

Tracks every citation used or planned for the manuscript: the claim it
supports, its DOI, and how that DOI was verified (per
`WRITING_RULES.md` rules 5 & 6). A citation may only be added to
`references.bib` and used in manuscript prose once its row here says
`VERIFIED`.

**Caveat applying to every VERIFIED row below:** verification in this
pass confirmed DOI -> title/venue/year match via `https://doi.org/<DOI>`
resolution or (where fetch was rate-limited) multiple independent
citing sources. It did NOT include a full character-by-character check
of author name lists/spelling against the original paper -- author
lists in `references.bib` were transcribed from search snippets and
should get one more pass against the actual paper page before final
submission, particularly for `price2024gencast` and `dai2025ddms`
which have long, multi-affiliation author lists.

## Verified citations (2026-08-14 verification pass)

| # | Claim it supports | Citation key | DOI | Verification method | Status |
|---|---|---|---|---|---|
| 1 | Closest comparator using LightGBM + aerosol features for lightning nowcasting; motivates LightGBM baseline framing (FINDINGS.md F1, C8) | `song2023lightning` | 10.1038/s41612-023-00451-x | Search snippet shows exact self-citation on the paper's own npj page ("npj Climate and Atmospheric Science (2023) 6:126 ; https://doi.org/10.1038/s41612-023-00451-x") | VERIFIED |
| 2 | Closest comparator CNN baseline for satellite-based lightning nowcasting; motivates CNN baseline framing (FINDINGS.md F3) | `cintineo2022lightningcast` | 10.1175/WAF-D-22-0019.1 | Multiple independent sources (AMS journal page, NOAA repository) agree on DOI/title/venue | VERIFIED |
| 3 | GenCast; independent corroboration of the blur/hedging mechanism (FINDINGS.md F4); diffusion model predicting residuals, same EDM framework | `price2024gencast` | 10.1038/s41586-024-08252-9 | User-provided URL, directly resolved earlier this session; title/venue confirmed | VERIFIED (author list needs one more pass, see caveat above) |
| 4 | Closely related diffusion+satellite convective nowcasting paper; required related-work citation (FINDINGS.md F3b) | `dai2025ddms` | 10.1073/pnas.2517520122 | Multiple independent sources (PNAS page, PubMed, HKUST research portal) agree on DOI/title/venue | VERIFIED (author list needs one more pass, see caveat above) |
| 5 | EDM/Karras diffusion framework, the basis for this project's own diffusion model architecture | `karras2022edm` | 10.48550/arXiv.2206.00364 | NeurIPS proceedings version has no standard Crossref DOI (confirmed -- NeurIPS papers generally don't). arXiv preprint DOI cross-verified via a Springer Nature-published book chapter citing the identical DOI string, plus Semantic Scholar. Direct doi.org fetch was rate-limited, not attempted successfully -- retry before final submission if possible | VERIFIED (via cross-citation, not direct resolution -- see note) |
| 6 | CRPS metric and its reliability/resolution/uncertainty decomposition, used throughout evaluate.py | `gneiting2007scoring` | 10.1198/016214506000001437 | Confirmed consistently across many independent citing sources (Taylor & Francis publisher page, multiple arXiv papers, CRAN package docs) | VERIFIED |
| 7 | Fractions Skill Score (FSS), used throughout evaluate.py/evaluate_cnn.py/evaluate_lightgbm.py for spatial-tolerance verification | `roberts2008fss` | 10.1175/2007MWR2123.1 | Confirmed consistently across many independent sources including the AMS journal's own page and multiple follow-on FSS papers (ECMWF, Mittermaier et al.) | VERIFIED |
| 8 | Closest comparator paper for the CNN baseline's exact architecture/training choices (FINDINGS.md F3, C6/C7); also strengthens AIES journal candidacy | `metzl2025physical` | 10.1175/AIES-D-25-0035.1 | Confirmed via AMS journal's own page (title, abstract, "Artificial Intelligence for the Earth Systems Volume 4 Issue 4 (2025)" match exactly) -- also resolved status update: previously recorded as "in review", now confirmed published | VERIFIED |
| 9 | pySTEPS / optical-flow extrapolation methodology (Methods, baselines) | `pulkkinen2019pysteps` | 10.5194/gmd-12-4185-2019 | Confirmed consistently across many independent sources (Copernicus/GMD's own journal page, ProQuest, ResearchGate, Semantic Scholar, the pySTEPS project's own site) | VERIFIED |
| 10 | LightGBM algorithm itself (Methods, LightGBM baseline) | `ke2017lightgbm` | 10.5555/3294996.3295074 | NeurIPS proceedings version has no independent Crossref DOI (same situation as Karras et al. 2022) and, unlike Karras et al., no arXiv preprint exists either -- confirmed via multiple searches. The 10.5555 identifier is an ACM Digital Library DOI for their mirror of the proceedings (`dl.acm.org/doi/10.5555/3294996.3295074`), consistently cited alongside the plain NeurIPS proceedings reference across many independent papers. Direct doi.org resolution not separately attempted -- retry before final submission if possible | VERIFIED (via ACM DL mirror DOI + cross-citation, not direct resolution -- see note) |

## Verification pass 2026-12-01 (Results section, v2 data)

Direct Crossref/doi.org resolution is blocked from this environment (URL allowlist), so every row
below was checked against at least two independent sources showing the same DOI and bibliographic
data (rule 6 fallback). Re-resolve via doi.org before submission.

| # | Claim it supports | Citation key | DOI | Verification | Status |
|---|---|---|---|---|---|
| 11 | The Congo basin and African Great Lakes contain several of the most lightning-active locations on Earth (Results, first subsection) | `albrecht2016hotspots` | 10.1175/BAMS-D-14-00193.1 | NOAA Institutional Repository record and PDF (DOI printed on the article), Univ. São Paulo repository (vol. 97, no. 11, pp. 2051--2068), NII CiNii record, NASA GHRC author manuscript; abstract states the 0.5-degree highest-flash-rate hotspot is in the Congo basin and that Africa has the most hotspots | VERIFIED (two+ independent sources) |
| 5 (re-check) | EDM framework | `karras2022edm` | 10.48550/arXiv.2206.00364 | arXiv abstract page itself lists "https://doi.org/10.48550/arXiv.2206.00364, arXiv-issued DOI via DataCite"; NeurIPS 2022 proceedings page confirms title/authors/venue | VERIFIED (arXiv page, direct) |
| 8 (re-check) | CNN design (Table 1) | `metzl2025physical` | 10.1175/AIES-D-25-0035.1 | DLR elib record of the published version (AIES 4(4), pp. 1--18, doi printed, official AMS URL); arXiv 2504.09994 (title match). AUTHOR ORDER DISCREPANCY: arXiv v1/v2 lists Metzl, Vahid Yousefnia, Müller, Poli, Celano, Bölle; DLR elib lists Metzl, Vahid Yousefnia, Bölle, Müller, Poli, Celano. references.bib follows arXiv -- check the AMS article page before submission | VERIFIED (DOI); author order TO CHECK |
| 9 (re-check) | Optical-flow baselines (Table 1) | `pulkkinen2019pysteps` | 10.5194/gmd-12-4185-2019 | GMD article page and its JATS XML (article-id DOI, vol. 12, issue 10, pp. 4185--4219), NASA ADS | VERIFIED |
| 10 (re-check) | LightGBM (Table 1) | `ke2017lightgbm` | none | NeurIPS 2017 proceedings metadata (Advances in Neural Information Processing Systems 30, pp. 3146--3154; authors as in bib). The ACM mirror identifier 10.5555/3294996.3295074 used earlier could NOT be confirmed by any source in this pass and was REMOVED; the entry now cites the proceedings URL. NeurIPS proceedings have no DOI and there is no arXiv version | VERIFIED (no DOI exists) |

Deferred to the Discussion pass (not used in Results):
- Mecikalski & Bedka (2006), Mon. Wea. Rev. 134, 49--78 -- satellite IR precursors of convective initiation. Bibliographic data confirmed from the authors' PDF; the DOI (expected 10.1175/MWR3062.1) is NOT printed on the paper and could not be confirmed by any source in this pass -- do not use until confirmed.
- MTG-LI detection performance: Viticchié et al., "Meteosat Third Generation Lightning Imager Detection Performances", EGUsphere preprint 10.5194/egusphere-2026-3177 (flash detection efficiency 70% day, 95% night, 87.4% average; GLD360, EUCLID, GLM-16/-19 references; July 2024--December 2025). Check whether the final AMT version is published and cite that.

## Known claims still needing a citation search (not yet started)

These are claims already made in `FINDINGS.md`/session discussion that
will appear in the manuscript and need their own citation-and-DOI-
verification pass before drafting the relevant section. Listed here so
a future session doesn't have to reconstruct this list from scratch.

| Claim | Likely citation direction | Status |
|---|---|---|
| Central Africa has among the highest lightning flash-rate densities globally (motivates region choice in Introduction) | Christian et al. 2003 (LIS/OTD climatology) or a more recent WWLLN-based climatology | NOT YET SEARCHED |
| MTG-FCI / MSG-SEVIRI instrument description (Methods, data section) | EUMETSAT technical documentation or a Schmetz-et-al.-style instrument description paper (note: Metzl et al. 2025's own reference list cites Schmetz et al. 2002 for MSG -- worth checking if that's the right citation for our MTG-FCI description too, or if a separate MTG-specific citation is needed since MTG is a different generation than MSG) | NOT YET SEARCHED |
| Aerosol invigoration of convection / cloud microphysics mechanism (Discussion, future-work paragraph on aerosol data, if included) | Rosenfeld et al. or Altaratz et al. review-type citations discussed conversationally this session -- NONE of these have been searched or DOI-verified, currently just names from training-data recall | NOT YET SEARCHED |
| "Double penalty" effect in spatial verification / motivation for FSS-style metrics over pointwise metrics (Discussion, F4 mechanism) | Possibly folds into the Roberts & Lean 2008 citation already verified, or may need an additional citation specifically on the double-penalty problem (e.g. work by Baldwin & Kain, or Ebert 2008/2009 review of spatial verification methods) | NOT YET SEARCHED |
| U-Net architecture (Methods, CNN baseline architecture description) | Ronneberger et al. 2015 -- name recalled from training data (also appears in Metzl et al.'s own reference list per the search results this session), DOI NOT YET VERIFIED here | NOT YET SEARCHED |
| Trapezoidal (linearly interpolated) PR-AUC is optimistic, especially for forecasts with few distinct score values; average precision is the non-interpolated alternative (Methods, verification metrics) | Davis & Goadrich 2006, ICML, 'The relationship between precision-recall and ROC curves' -- recalled from training data, DOI NOT YET VERIFIED | NOT YET SEARCHED |
| Closest comparators (LightningCast, Metzl et al. 2025) predict lightning OCCURRENCE (>= 1 detected flash/stroke), supporting AFA >= 1 as the primary event definition (Methods) | cintineo2022lightningcast, metzl2025physical -- both already VERIFIED as citations, but THIS SPECIFIC CLAIM about their target definition is from recall; check each paper's methods before stating it | NOT YET CHECKED |
| DDPM / diffusion models foundational citation, if the Introduction wants a citation predating Karras et al. for the general diffusion-model concept | Ho et al. 2020 (DDPM) or Sohl-Dickstein et al. 2015 -- NOT YET SEARCHED |

**Process reminder:** before any of the above gets used in drafted
prose, move it through the same search -> cross-check -> doi.org
resolution -> ledger `VERIFIED` -> `references.bib` pipeline as the
8 entries above. Do not draft a sentence citing any of these from
memory alone.

## Case-study event sources (news reports, no DOIs) -- added 2026-11-30

The media-reported events used for the case-study figure are tracked separately in
`case_events_sources.md` (claim, source, damage, verification status, discrepancies), with BibTeX
in `references_events.bib` and a draft Supplementary Table 2 in `supp_table_events.tex`. News items
have no DOI; verification = URL opened and date/place/impacts checked against the article text.
They are cited in the Supplementary Information, not in the main numbered reference list.

## Verification pass 2026-12-01 (Methods)

doi.org/Crossref still blocked from this environment; each row was checked against at least two
independent sources showing the same DOI and bibliographic data. Re-resolve via doi.org before submission.

| # | Claim it supports | Citation key | DOI | Verification | Status |
|---|---|---|---|---|---|
| 12 | MTG imager carries FCI and LI (Methods, data) | `holmlund2021mtg` | 10.1175/BAMS-D-19-0304.1 | Article PDF itself (BAMS May 2021, first page E990, DOI and 20 authors printed, initials as printed); ESA MTG pages (FCI + LI on MTG-I). End page not confirmed, so bib gives start page only | VERIFIED |
| 13 | Farnebäck optical flow (Methods, reference forecasts) | `farneback2003` | 10.1007/3-540-45103-X_50 | doi.org landing page in search index; Linköping paper page (SCIA 2003, LNCS 2749, pp. 363--370); R package reference citing the same DOI | VERIFIED |
| 14 | U-Net (Methods, CNN) | `ronneberger2015unet` | 10.1007/978-3-319-24574-4_28 | BibSonomy record (%R DOI, MICCAI 2015, pp. 234--241); Freiburg LMB page (LNCS 9351: 234--241); doi.org landing page | VERIFIED |
| 15 | Step-wise AP avoids the optimistic linear interpolation in PR space (Methods, verification) | `davis2006pr` | 10.1145/1143844.1143874 | researchr/dblp record (ICML 2006, pp. 233--240, DOI); mlanthology (DOI); paper abstract states "in PR space it is incorrect to linearly interpolate between points" | VERIFIED |
| 16 | Isotonic recalibration (Methods, area probabilities) | `zadrozny2002calibration` | 10.1145/775047.775151 | BibSLEIGH (KDD 2002, pp. 694--699, DOI); reference lists of arXiv 2002.10199 and arXiv 2010.00844 (same DOI and pages) | VERIFIED |
| 17 | Brier score (Methods, verification) | `brier1950` | 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2 | Reference list of a KoreaScience article (full DOI); Wikipedia reference (same DOI, MWR 78, 1--3) | VERIFIED |
| 18 | Permutation importance (Methods, attribution) | `breiman2001rf` | 10.1023/A:1010933404324 | dx.doi.org landing page; BibSonomy (two records); mlanthology; ProQuest (Machine Learning 45, 5--32) | VERIFIED |
| 19 | Effective-number weighting of the AFA loss (Methods, diffusion model) | `cui2019classbalanced` | none in bib | CVF open-access page (CVPR 2019, pp. 9268--9277, authors). IEEE DOI 10.1109/CVPR.2019.00949 seen only on mlanthology (one source), so the bib cites the CVF page instead; add the DOI once resolved | VERIFIED (no DOI) |
| 20 | Adam optimiser (Methods, CNN) | `kingma2015adam` | 10.48550/arXiv.1412.6980 | arXiv abstract page (arXiv-issued DOI, ICLR 2015 comment); NASA ADS (same DOI) | VERIFIED |
| 21 | AdamW (Methods, diffusion model) | `loshchilov2019adamw` | 10.48550/arXiv.1711.05101 | arXiv abstract page (arXiv-issued DOI, "Published as a conference paper at ICLR 2019"); NASA ADS | VERIFIED |
| 2/8 (claim check) | LightningCast and Metzl et al. predict lightning OCCURRENCE (Methods, event definition) | `cintineo2022lightningcast`, `metzl2025physical` | -- | LightningCast: NOAA repository abstract and CIMSS slides ("probability of >= 1 GLM flash in the next 60 min"); Metzl et al.: arXiv 2504.09994 statement ("predicting the probability of lightning occurrence") | CHECKED |

Dropped in this pass: Hamill (1999, Wea. Forecasting) for paired resampling -- DOI not confirmed by any
source; the Methods describe the bootstrap without a citation.

## Verification pass 2026-12-01 (Introduction and Discussion)

| # | Claim it supports | Citation key | DOI | Verification | Status |
|---|---|---|---|---|---|
| 22 | Night-time Lake Victoria thunderstorms cause boating accidents killing thousands of fishermen yearly; satellite-based early-warning prototype (Intro, Discussion) | `thiery2017views` | 10.1088/1748-9326/aa7521 | TU Delft repository record (ERL 12(7), 074012, DOI) and the TU Delft PDF cover (same DOI); British Library record | VERIFIED |
| 23 | NWP skill over Africa low even < 24 h; radar largely absent; need for satellite nowcasting (Intro, Discussion) | `roberts2022africa` | 10.1002/wea.3936 | CentAUR (Reading), White Rose, KIT library and Météo-France records (Weather 77(7), 250--256) | VERIFIED |
| 24 | Optical flow of satellite rain rates over West Africa has skill to 2 h at 10 km and 4 h at 200 km (Intro, Discussion) | `burton2022westafrica` | 10.1175/WAF-D-21-0051.1 | White Rose record and PDF file name; BVB library record (WAF 37(4), 445--455, DOI) | VERIFIED |
| 25 | Advection-based nowcasting struggles with convective initiation; deep generative nowcasting of precipitation (Intro, Discussion) | `ravuri2021dgmr` | 10.1038/s41586-021-03854-z | PMC (Nature 597, 672--677), Crossref API record, RePEc | VERIFIED |
| 26 | Multi-source thunderstorm nowcasting in Switzerland: radar the most important predictor (Intro) | `leinonen2023thunderstorm` | 10.1029/2022GL101626 | DOAJ record (GRL 50(8)); arXiv 2211.01001 "Related DOI" | VERIFIED |
| 27 | MTG-LI data since July 2024; flash detection efficiency 70% day, 95% night, 87.4% mean, > 90% over Africa (0--35 N) (Intro, Discussion) | `viticchie2026li` | 10.5194/amt-19-6625-2026 | AMT article page (19(20), 6625--6642, 20 Oct 2026, abstract and Sect. 4); AMT special-issue record and EGUsphere preprint 10.5194/egusphere-2026-3177 (same authors and figures). Replaces the preprint deferred earlier | VERIFIED |
| 28 | ML nowcasting of tropical convective initiation and intensification from satellite brightness temperature, tested over Congo (Intro) | `smith2025siinownet` | 10.1175/AIES-D-25-0043.1 | White Rose PDF ("Early Online Release ... assigned DOI 10.1175/AIES-D-25-0043.1"); Plymouth Marine Lab repository record (same DOI). Volume/pages not yet assigned -- update before submission | VERIFIED (early online) |
| 29 | Deep learning nowcasting of convective cores over Africa from MSG infrared, 1--6 h (Intro) | `ahmad2026netncc` | 10.1002/qj.70284 | NORA record (authors, QJRMS e70284, DOI, 28 Aug 2026) and NORA PDF (DOI printed). Volume not listed -- update before submission | VERIFIED |
| 2 (claim check) | LightningCast often gives >= 20 min lead time to new lightning (Discussion) | `cintineo2022lightningcast` | -- | NOAA repository abstract ("frequently provides 20 min or more of lead time to new lightning activity") | CHECKED |

Considered but not used (DOI not confirmed in this pass): Holle (2016, Weather Clim. Soc. 8, 35--42;
global lightning fatality rates), Mecikalski & Bedka (2006, MWR 134, 49--78), Goodman et al. (2013,
GLM, Atmos. Res.). Also found and not cited: Ahmad et al. QJRMS e70303 (object-based convective-core
nowcasting; author list not confirmed); Enno et al. 2026, AMT 19, 6681 (first year of MTG-LI); the
authors' EGU25 abstract (Landa, Price, Reuveni; EGU25-9121).
