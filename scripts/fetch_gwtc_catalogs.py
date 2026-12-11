#!/usr/bin/env python3
"""
Fetch and audit public LIGO/Virgo/KAGRA GWTC event-summary JSON catalogs from GWOSC.

Downloads lightweight event-summary JSONs (NOT bulk strain/posterior HDF5 files)
into a temporary scratch directory (/tmp/gwosc_raw by default), verifies catalog
overlap/deduplication across GWTC-1/2/2.1/3/4.0/4.1/5.0 against the cumulative
GWTC release, audits missing fields and fiducial cosmology conventions, and writes
clean outputs into data/ligo/:
  - data/ligo/gwtc_confident_summary.csv      (273 deduplicated confident BBHs, m2 > 3 M_sun)
  - data/ligo/gwtc_all_confident_events.csv   (all 391 deduplicated GWTC confident events)
  - data/ligo/catalog_metadata.json           (complete catalog & caveat audit metadata)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

GWOSC_INDEX_URL = "https://gwosc.org/eventapi/json/"
REQUEST_TIMEOUT_SEC = 20

# Chronological/versioned order of official LVK confident GWTC catalogs:
# later entries supersede earlier entries for overlapping commonName values.
CONFIDENT_RELEASE_ORDER = [
    "GWTC-1-confident",
    "GWTC-2.1-confident",
    "GWTC-3-confident",
    "GWTC-4.1",
    "GWTC-5.0",
]

AUX_CATALOGS_TO_AUDIT = [
    "GWTC-2",
    "GWTC-2.1-marginal",
    "GWTC-2.1-auxiliary",
    "GWTC-3-marginal",
    "GWTC-4.0",
    "O3_Discovery_Papers",
    "O4_Discovery_Papers",
    "IAS-O3a",
    "GWTC",
]

CORE_SUMMARY_COLUMNS = [
    "event_id",
    "commonName",
    "catalog.shortName",
    "GPS",
    "version",
    "mass_1_source",
    "mass_1_source_lower",
    "mass_1_source_upper",
    "mass_2_source",
    "mass_2_source_lower",
    "mass_2_source_upper",
    "chirp_mass_source",
    "chirp_mass_source_lower",
    "chirp_mass_source_upper",
    "total_mass_source",
    "total_mass_source_lower",
    "total_mass_source_upper",
    "final_mass_source",
    "final_mass_source_lower",
    "final_mass_source_upper",
    "luminosity_distance",
    "luminosity_distance_lower",
    "luminosity_distance_upper",
    "redshift",
    "redshift_lower",
    "redshift_upper",
    "chi_eff",
    "chi_eff_lower",
    "chi_eff_upper",
    "network_matched_filter_snr",
    "network_matched_filter_snr_lower",
    "network_matched_filter_snr_upper",
    "p_astro",
    "far",
    "p_astro_gwtc1_fallback",
    "far_gwtc1_fallback",
    "p_astro_effective",
    "far_effective",
    "has_pe",
    "is_bbh_m2_gt_3",
    "passes_far_lt_1yr",
    "source_class",
    "fiducial_cosmology_hint",
    "reference",
    "jsonurl",
]


def fetch_json(url: str, dest: Path, refresh: bool = False) -> tuple[dict[str, Any], int]:
    if dest.exists() and not refresh:
        raw = dest.read_bytes()
        return json.loads(raw), len(raw)
    resp = requests.get(url, timeout=REQUEST_TIMEOUT_SEC)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return resp.json(), len(resp.content)


def classify_event(row: pd.Series) -> str:
    if not row["has_pe"]:
        return "NO_PE"
    m1 = row["mass_1_source"]
    m2 = row["mass_2_source"]
    if m2 > 3.0:
        return "BBH"
    if m1 <= 3.0 and m2 <= 3.0:
        return "BNS"
    return "NSBH_or_MassGap"


def fiducial_cosmo_hint(catalog_name: str) -> str:
    if catalog_name in {"GWTC-1-confident", "GWTC-2.1-confident", "GWTC-3-confident"}:
        return "Planck15_LVK (H0=67.9, Om0=0.3065)"
    if catalog_name in {"GWTC-4.0", "GWTC-4.1", "GWTC-5.0"}:
        return "Planck18 (H0=67.4, Om0=0.315)"
    return "unknown"


def summarize_range(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna()
    if clean.empty:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": int(len(clean)),
        "min": float(clean.min()),
        "median": float(clean.median()),
        "max": float(clean.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & audit GWOSC GWTC event-summary catalogs.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/tmp/gwosc_raw"),
        help="Scratch directory for raw GWOSC event-summary JSONs (kept out of git repo).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download from GWOSC even if cached in --raw-dir.",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    out_dir = root_dir / "data" / "ligo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch GWOSC catalog index
    index_data, index_bytes = fetch_json(GWOSC_INDEX_URL, args.raw_dir / "index.json", refresh=args.refresh)
    available_catalogs = list(index_data.keys())

    # 2. Fetch relevant catalogs (all lightweight event-summary JSONs, no strain files)
    catalog_events: dict[str, dict[str, Any]] = {}
    catalog_sizes: dict[str, dict[str, Any]] = {}
    to_fetch = list(dict.fromkeys(CONFIDENT_RELEASE_ORDER + AUX_CATALOGS_TO_AUDIT))
    for cat_name in to_fetch:
        if cat_name not in index_data:
            raise RuntimeError(f"Expected catalog '{cat_name}' not found on GWOSC index!")
        url = index_data[cat_name]["url"]
        payload, nbytes = fetch_json(url, args.raw_dir / f"{cat_name}.json", refresh=args.refresh)
        evs = payload.get("events", {})
        catalog_events[cat_name] = evs
        catalog_sizes[cat_name] = {
            "url": url,
            "json_bytes": int(nbytes),
            "event_count": int(len(evs)),
        }

    # 3. Build deduplicated union from official confident catalogs in release order
    merged_by_cname: dict[str, dict[str, Any]] = {}
    superseded_log: list[dict[str, str]] = []
    for cat_name in CONFIDENT_RELEASE_ORDER:
        for ev_id, ev_data in catalog_events[cat_name].items():
            cname = ev_data["commonName"]
            if cname in merged_by_cname:
                prev = merged_by_cname[cname]
                superseded_log.append(
                    {
                        "commonName": cname,
                        "superseded_catalog": prev["catalog.shortName"],
                        "superseded_event_id": prev["event_id"],
                        "active_catalog": ev_data["catalog.shortName"],
                        "active_event_id": ev_id,
                    }
                )
            merged_by_cname[cname] = {"event_id": ev_id, **ev_data}

    # 4. Cross-check merged union against GWOSC's cumulative "GWTC" endpoint
    gwtc_cum = catalog_events["GWTC"]
    gwtc_by_cname = {v["commonName"]: (k, v) for k, v in gwtc_cum.items()}
    assert set(merged_by_cname.keys()) == set(gwtc_by_cname.keys()), (
        f"Mismatch between merged union ({len(merged_by_cname)}) and GWTC ({len(gwtc_by_cname)})!"
    )
    for cname, rec in merged_by_cname.items():
        cum_id, _ = gwtc_by_cname[cname]
        assert rec["event_id"] == cum_id, f"Version mismatch for {cname}: {rec['event_id']} vs {cum_id}"

    # Check GPS-time proximity (< 10 s) inside deduplicated set
    gps_sorted = sorted(
        [(r["commonName"], r["catalog.shortName"], r["GPS"]) for r in merged_by_cname.values()],
        key=lambda x: x[2],
    )
    close_gps_pairs = []
    for i in range(len(gps_sorted) - 1):
        dt = abs(gps_sorted[i + 1][2] - gps_sorted[i][2])
        if dt < 10.0:
            close_gps_pairs.append((gps_sorted[i], gps_sorted[i + 1], dt))
    assert not close_gps_pairs, f"Unexpected close-GPS duplicates: {close_gps_pairs}"

    # 5. Audit GWTC-1 fallback p_astro / far (omitted in GWTC-2.1-confident for the 10 GWTC-1 BBHs)
    gwtc1_by_cname = {v["commonName"]: v for v in catalog_events["GWTC-1-confident"].values()}

    # 6. Build DataFrame and derived audit columns
    df = pd.DataFrame(list(merged_by_cname.values()))
    df = df.sort_values(["GPS", "commonName"]).reset_index(drop=True)

    df["p_astro_gwtc1_fallback"] = df["commonName"].map(
        lambda cn: gwtc1_by_cname[cn].get("p_astro") if cn in gwtc1_by_cname else np.nan
    )
    df["far_gwtc1_fallback"] = df["commonName"].map(
        lambda cn: gwtc1_by_cname[cn].get("far") if cn in gwtc1_by_cname else np.nan
    )
    df["p_astro_effective"] = df["p_astro"].fillna(df["p_astro_gwtc1_fallback"])
    df["far_effective"] = df["far"].fillna(df["far_gwtc1_fallback"])

    pe_req = ["mass_1_source", "mass_2_source", "luminosity_distance", "redshift"]
    df["has_pe"] = df[pe_req].notna().all(axis=1)
    df["is_bbh_m2_gt_3"] = df["has_pe"] & (df["mass_2_source"] > 3.0)
    df["passes_far_lt_1yr"] = df["far_effective"] < 1.0
    df["source_class"] = df.apply(classify_event, axis=1)
    df["fiducial_cosmology_hint"] = df["catalog.shortName"].map(fiducial_cosmo_hint)

    for col in CORE_SUMMARY_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df_all = df[CORE_SUMMARY_COLUMNS].copy()
    df_bbh = df_all[df_all["is_bbh_m2_gt_3"]].copy().reset_index(drop=True)

    # Save clean CSVs
    bbh_csv_path = out_dir / "gwtc_confident_summary.csv"
    all_csv_path = out_dir / "gwtc_all_confident_events.csv"
    df_bbh.to_csv(bbh_csv_path, index=False)
    df_all.to_csv(all_csv_path, index=False)

    # 7. Check overlap / demotion statistics for GWTC-2 vs 2.1 and GWTC-4.0 vs 4.1
    n_c2 = {v["commonName"] for v in catalog_events["GWTC-2"].values()}
    n_c21 = {v["commonName"] for v in catalog_events["GWTC-2.1-confident"].values()}
    n_c21_marg = {v["commonName"] for v in catalog_events["GWTC-2.1-marginal"].values()}
    n_c21_aux = {v["commonName"] for v in catalog_events["GWTC-2.1-auxiliary"].values()}

    n_c40 = {v["commonName"] for v in catalog_events["GWTC-4.0"].values()}
    n_c41 = {v["commonName"] for v in catalog_events["GWTC-4.1"].values()}

    o3_disc_not_in_gwtc = sorted(
        {v["commonName"] for v in catalog_events["O3_Discovery_Papers"].values()} - set(merged_by_cname)
    )
    o4_disc_not_in_gwtc = sorted(
        {v["commonName"] for v in catalog_events["O4_Discovery_Papers"].values()} - set(merged_by_cname)
    )

    # Check missing fields across BBH and all confident events
    inspect_cols = [
        "mass_1_source",
        "mass_2_source",
        "chirp_mass_source",
        "total_mass_source",
        "final_mass_source",
        "luminosity_distance",
        "redshift",
        "chi_eff",
        "network_matched_filter_snr",
        "network_matched_filter_snr_lower",
        "p_astro",
        "far",
        "p_astro_effective",
        "far_effective",
    ]
    bbh_missing = {c: int(df_bbh[c].isna().sum()) for c in inspect_cols if df_bbh[c].isna().sum() > 0}
    all_missing = {c: int(df_all[c].isna().sum()) for c in inspect_cols if df_all[c].isna().sum() > 0}

    metadata = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_index_url": GWOSC_INDEX_URL,
        "available_gwosc_catalogs": available_catalogs,
        "audited_catalogs": catalog_sizes,
        "deduplication": {
            "release_order_applied": CONFIDENT_RELEASE_ORDER,
            "cumulative_gwtc_exact_match": True,
            "total_unique_confident_events": int(len(df_all)),
            "events_with_parameter_estimation": int(df_all["has_pe"].sum()),
            "events_without_parameter_estimation": int((~df_all["has_pe"]).sum()),
            "confident_bbh_m2_gt_3": int(len(df_bbh)),
            "confident_bbh_m2_gt_3_and_far_lt_1yr": int(df_bbh["passes_far_lt_1yr"].sum()),
            "non_bbh_pe_events_m2_le_3": int((df_all["has_pe"] & (~df_all["is_bbh_m2_gt_3"])).sum()),
            "counts_by_active_catalog_all": {
                k: int(v) for k, v in df_all["catalog.shortName"].value_counts().items()
            },
            "counts_by_active_catalog_bbh": {
                k: int(v) for k, v in df_bbh["catalog.shortName"].value_counts().items()
            },
            "counts_by_source_class": {
                k: int(v) for k, v in df_all["source_class"].value_counts().items()
            },
            "overlaps_and_supersessions": {
                "GWTC-1_to_GWTC-2.1": {
                    "superseded_bbhs_count": len(superseded_log),
                    "superseded_bbhs": [x["commonName"] for x in superseded_log],
                    "retained_only_in_GWTC-1": ["GW170817"],
                },
                "GWTC-2_to_GWTC-2.1": {
                    "gwtc2_total": len(n_c2),
                    "retained_in_gwtc21_confident": len(n_c2 & n_c21),
                    "demoted_to_marginal": sorted(n_c2 & n_c21_marg),
                    "demoted_to_auxiliary": sorted(n_c2 & n_c21_aux),
                    "new_in_gwtc21_confident": len(n_c21 - n_c2 - set(gwtc1_by_cname)),
                },
                "GWTC-4.0_to_GWTC-4.1": {
                    "gwtc40_total": len(n_c40),
                    "retained_in_gwtc41": len(n_c40 & n_c41),
                    "new_in_gwtc41": sorted(n_c41 - n_c40),
                },
                "discovery_papers_outside_GWTC": {
                    "O3_Discovery_Papers": o3_disc_not_in_gwtc,
                    "O4_Discovery_Papers": o4_disc_not_in_gwtc,
                },
            },
        },
        "bbh_parameter_ranges": {
            col: summarize_range(df_bbh[col])
            for col in [
                "mass_1_source",
                "mass_2_source",
                "chirp_mass_source",
                "total_mass_source",
                "final_mass_source",
                "luminosity_distance",
                "redshift",
                "chi_eff",
                "network_matched_filter_snr",
                "p_astro_effective",
                "far_effective",
            ]
        },
        "missing_fields": {
            "in_bbh_summary_csv": bbh_missing,
            "in_all_confident_csv": all_missing,
        },
        "phase4_caveats": [
            "Error bars (*_lower, *_upper) are signed 90% credible interval offsets relative to the posterior median (lower <= 0, upper >= 0), NOT 1-sigma standard deviations.",
            "GWTC redshift and source-frame masses (*_source) are NOT independent of cosmology: redshift is derived from luminosity_distance assuming flat LCDM (Planck15 H0=67.9, Om0=0.3065 in GWTC-1/2.1/3 vs Planck18 H0=67.4, Om0=0.315 in GWTC-4.1/5.0), and redshift is rounded to 2 decimal places (0.01).",
            "Detector-frame chirp_mass is null across GWTC-2.1/3/4.1/5.0 event-summary JSONs; reconstruct m_det = m_src * (1 + z_fid) or pull Zenodo posterior samples when testing alternative cosmologies / CCBH coupling.",
            "GWTC-4.1 (88/140 with PE; 52 search-only) and GWTC-5.0 (104/161 with PE; 57 search-only) only release PE for events passing FAR < 1/yr (with 2-3 search-only exceptions having FAR <= 1/yr), whereas GWTC-2.1/3 ran PE on all p_astro > 0.5 candidates (leaving 14 BBHs with FAR > 1/yr, up to FAR=140/yr). Use passes_far_lt_1yr==True (N=259 BBHs) for a uniform significance cut.",
            "The 10 GWTC-1 BBHs updated in GWTC-2.1-confident have p_astro=null and far=null in GWTC-2.1-confident; p_astro_effective/far_effective backfill these from GWTC-1-confident (all p_astro>=0.98, far<=0.02/yr) so a naive far<1 filter does not drop GW150914.",
            "9 BBHs (2 in GWTC-4.1, 7 in GWTC-5.0) lack chi_eff in GWOSC summary JSONs; 190 O4 BBHs lack network_matched_filter_snr_lower/upper.",
            "O4_Discovery_Papers contains GW250207_115645 (2025-02-07 UTC, SNR=68.91, m1=35.2, m2=30.6, dL=187 Mpc, z=0.04) from after the GWTC-5.0 O4b cutoff (2025-01-20), not yet in cumulative GWTC.",
            "Summary JSONs contain no sky localization (RA/Dec) or full posterior samples; bright/dark standard-siren tests require either GW170817 (BNS in gwtc_all_confident_events.csv), spectral-siren mass features, or external Zenodo skymaps/samples.",
        ],
        "output_files": {
            "bbh_summary_csv": {
                "path": str(bbh_csv_path.relative_to(root_dir)),
                "rows": int(len(df_bbh)),
                "bytes": int(bbh_csv_path.stat().st_size),
            },
            "all_confident_csv": {
                "path": str(all_csv_path.relative_to(root_dir)),
                "rows": int(len(df_all)),
                "bytes": int(all_csv_path.stat().st_size),
            },
        },
    }

    meta_path = out_dir / "catalog_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Fetched & audited {len(available_catalogs)} GWOSC catalogs.")
    print(f"Wrote {bbh_csv_path} ({len(df_bbh)} BBH rows, {bbh_csv_path.stat().st_size} bytes)")
    print(f"Wrote {all_csv_path} ({len(df_all)} all-GWTC rows, {all_csv_path.stat().st_size} bytes)")
    print(f"Wrote {meta_path} ({meta_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
