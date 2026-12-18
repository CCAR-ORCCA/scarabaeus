// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

// Writes the Python stub `scarabaeus/units/__init__.pyi`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use scarabaeus_core::units::{PARSE_ORDER, PARSE_TABLE, PREFIXES, UNITS};

const HEADER: &str = "\
# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# Generated during build by crates/scarabaeus-ext/build.rs from the Rust unit table.
# DO NOT EDIT.
\"\"\" All named units";

/// Long name of a parsed unit: "kilonewton"
fn long_name(symbol: &str) -> String {
    let parsed = &PARSE_TABLE[symbol];
    let unit = UNITS[parsed.unit].long_name;
    match parsed.prefix {
        None => unit.to_string(),
        Some(i) => {
            let sep = if unit.contains(' ') { "-" } else { "" };
            format!("{}{sep}{unit}", PREFIXES[i].long_name)
        }
    }
}

fn render() -> String {
    let mut out = String::from(HEADER);
    for symbol in PARSE_ORDER {
        write!(out, "\n{symbol}: Units\n\"\"\" {} ({symbol}) \"\"\"\n", long_name(symbol)).unwrap();
    }
    out
}

/// The `python-source` directory from the workspace pyproject.toml ("src" if unset).
fn python_source(root: &Path) -> PathBuf {
    let dir = fs::read_to_string(root.join("pyproject.toml"))
        .ok()
        .and_then(|text| {
            text.lines()
                .map(str::trim)
                .find(|line| line.starts_with("python-source"))
                .and_then(|line| line.split('"').nth(1).map(str::to_string))
        })
        .unwrap_or_else(|| "src".to_string());
    root.join(dir)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("..").join("..");
    let units_dir = python_source(&root).join("scarabaeus").join("units");
    let stub = units_dir.join("__init__.pyi");

    // building outside the repository (e.g. from a crate package): nothing to write
    if !units_dir.is_dir() {
        println!("cargo:warning=no {} directory: units stub not written", units_dir.display());
        return;
    }

    // regenerate if someone edits or deletes the stub
    println!("cargo:rerun-if-changed={}", stub.display());

    let text = render();
    if fs::read_to_string(&stub).ok().as_deref() != Some(text.as_str()) {
        fs::write(&stub, text).unwrap_or_else(|e| panic!("writing {}: {e}", stub.display()));
    }
}