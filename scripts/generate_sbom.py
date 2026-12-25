"""Generate a CycloneDX SBOM for the Enzyme-X environment (Phase 7, §4).

Reads installed distribution metadata via ``importlib.metadata`` — no extra
dependencies. Deterministic output (sorted components) so SBOM diffs in
release reviews are meaningful.

Usage:
    python scripts/generate_sbom.py [--out dist/sbom.cdx.json]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import distributions


def build_sbom() -> dict:
    components = []
    for dist in distributions():
        name = dist.metadata.get("Name")
        version = dist.metadata.get("Version")
        if not name or not version:
            continue
        component: dict = {
            "type": "library",
            "name": name,
            "version": version,
            "bom-ref": f"pkg:pypi/{name.lower()}@{version}",
            "purl": f"pkg:pypi/{name.lower()}@{version}",
        }
        licenses = []
        expr = dist.metadata.get("License-Expression")
        if expr:
            licenses.append({"license": {"name": expr}})
        else:
            for classifier in dist.metadata.get_all("Classifier") or []:
                if classifier.startswith("License :: OSI Approved :: "):
                    licenses.append({"license": {"name": classifier.split("::")[-1].strip()}})
                    break
        if licenses:
            component["licenses"] = licenses
        components.append(component)
    components.sort(key=lambda c: c["name"].lower())

    from enzyme_x import __version__

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": "urn:uuid:enzyme-x-sbom",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "tools": [{"vendor": "Enzyme-X", "name": "generate_sbom.py", "version": "1"}],
            "component": {
                "type": "application",
                "name": "enzyme-x",
                "version": __version__,
                "purl": f"pkg:pypi/enzyme-x@{__version__}",
            },
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="dist/sbom.cdx.json")
    args = parser.parse_args()
    sbom = build_sbom()
    path = args.out
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(sbom, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {path} with {len(sbom['components'])} components")


if __name__ == "__main__":
    main()
