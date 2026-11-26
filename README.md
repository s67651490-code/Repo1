# Lean 4 + Mathlib starter workspace

This is a starter project scaffold, **not a completed installation**: the execution environment currently has no working internet connection, so Lean/elan and Mathlib binaries/source could not be downloaded.

## Requirements
- elan (Lean version manager)
- Lean 4
- Lake
- Mathlib4 (managed as a Lake dependency)

## Setup (on a machine with internet)
1. Install elan using the official installer: https://elan.lean-lang.org/
2. In this folder, run:
   ```sh
   elan toolchain install stable
   lake update
   lake exe cache get
   lake build
   ```

The file `MyMathProject.lean` contains simple example proofs to check after installation.
