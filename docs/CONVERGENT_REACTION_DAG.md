# Convergent & Divergent Multi-Vessel Reaction Step DAGs (`lab_rehearsal.protocol_dag`)

`lab_rehearsal.protocol_dag` generalizes single-plate linear liquid-handling rehearsal to **multi-vessel convergent & divergent chemical synthesis DAGs** (`autolab-protocol-dag/v1`) with LLM experimental-section compilation, CEGAR safety repair, and cut-invariant formal digital-twin verification.

## Convergent & Divergent Synthesis Topology

Real synthetic procedures combine independent upstream preparation branches at **join nodes** and split biphasic mixtures into concurrent workup branches at **split nodes**:

```mermaid
flowchart TD
    A1["prep_a_charge: RMgBr in Et2O (flask_A)"] --> A2["prep_a_stir: 30 min @ 25 C (flask_A)"]
    B1["prep_b_dissolve: ketone_1 in THF (flask_B)"] --> B2["prep_b_cool: -78 C (flask_B)"]
    A2 -->|"RAW vessel:flask_A"| J["join_cannula: dropwise flask_A -> flask_B"]
    B2 -->|"RAW vessel:flask_B"| J
    J --> S["rxn_stir: 15 min (flask_B)"]
    S -->|"RAW <=60s"| Q["rxn_quench: sat_nh4cl (flask_B)"]
    Q --> P["workup_split: separatory phase_split"]
    P -->|"RAW"| C1["aq_back_extract: EtOAc (aqueous_phase_C)"]
    P -->|"RAW"| D1["org_dry_mgso4 (organic_phase_D)"]
    D1 --> D2["org_rotavap (organic_phase_D)"]
```

## Core Components

### 1. `ReactionProtocolDAG` (`autolab-protocol-dag/v1`)
- Models multi-vessel fleets (`VesselSpec` with `capacity_ml`, `max_safe_fill_ml = 0.80 * capacity_ml`, `pressurized`, `has_condenser`) across `charge`, `dissolve`, `cool`/`heat`, `stir`, `cannula_transfer` (join), `quench`, `phase_split` (divergent split), `extract`, `dry`, and `evaporate` operations.
- Synthesizes Bernstein `RAW`/`WAR`/`WAW` vessel hazard edges, applies lag-preserving transitive reduction, and computes `topological_ranks()`, `depth_layers()`, and `critical_path_s`.

### 2. `LLMReactionDAGCompiler` & CEGAR Safety-Repair Loop
- **Pluggable Backends**: Stdlib HTTPS JSON-schema clients (`OpenAICompatibleReactionClient`, `GeminiReactionClient`, `AnthropicReactionClient`) plus `OfflineChemistryProseBackend`. HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.
- **Passive-Voice Experimental-Section Inversion**: Parses journal-style experimental paragraphs (*"To an ice-cooled solution of ketone 1 (5.0 mL THF) in Flask B was added dropwise a freshly prepared solution of RMgBr (prepared separately in Flask A from Mg turnings and 10.0 mL Et2O at RT for 30 min)..."*) into two genuinely parallel upstream branches (`flask_A` and `flask_B`) joining at `cannula_transfer`, normalizing `"RT"` (`25 C`), `"ice-cooled"` (`0 C`), and `"dry ice/acetone"` (`-78 C`).
- **Fail-Closed Hazard Gate**: Rejects unspecified reagent volumes (`UnspecifiedReagentVolumeError`) and dangerous water-into-organometallic quench inversions (`IncompatibleQuenchInversionError`).
- **CEGAR Repair**: Iteratively feeds `FormalReactionDAGVerifier` counterexamples back to repair inverted draft edges, missing Bernstein edges, unlocked vessel sizing, and missing quench lag bounds.

### 3. `FormalReactionDAGVerifier`
Formally checks six safety and structural invariants before hardware execution:
1. **Topological Rank Certificate**: Verifies $\forall (u, v) \in E,\; \tau(u) < \tau(v)$.
2. **Bernstein Vessel-State Confluence**: Verifies static hazard completeness and simulates opposite topological linearizations to prove branch commutativity at every join node and terminal vessel state.
3. **80% Headspace Bound Across All Parallel Cuts**: Enumerates reachable downward-closed poset cuts (order ideals $I \subseteq V$) and verifies $V_k(I) \le 0.80 \cdot C_k$ for every vessel $k$.
4. **Solvent Boiling-Point Ceiling**: Blocks heating any open/unpressurized vessel above the normal boiling point $T_{\text{bp}}$ of any resident solvent (e.g., $\text{Et}_2\text{O}$ above $34.6\,^\circ\text{C}$, $\text{CH}_2\text{Cl}_2$ above $39.6\,^\circ\text{C}$, $\text{THF}$ above $66.0\,^\circ\text{C}$).
5. **Antoine Evaporation Bound**: Integrates $\log_{10} P_{\text{mmHg}}(T) = A - \frac{B}{C + T}$ over open-neck exposure times and flags excessive solvent boil-off ($> 25\%$).
6. **Quench `max_lag_s` DBM Certificate**: Solves Bellman-Ford difference constraints to emit either a valid start-time witness or a minimal negative-cycle deadline certificate.

## CLI Usage

```bash
python -m lab_rehearsal.protocol_dag demo
python -m lab_rehearsal.protocol_dag compile "To an ice-cooled solution of ketone 1 (5.0 mL THF) in Flask B was added dropwise a freshly prepared solution of RMgBr (prepared separately in Flask A from Mg turnings and 10.0 mL Et2O at RT for 30 min). After stirring 15 min, quench immediately (<= 60 s) with sat. NH4Cl (10 mL)."
```
