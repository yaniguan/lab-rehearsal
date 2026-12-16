/-!
# LabRehearsalLean: Formal L4 Wet-Lab Digital Twin, Rusty-SOP Gate & Negative-Result Ledger

Self-contained Lean 4.36.0 formalization for `lab-rehearsal` (L4 Stateful Wet-Lab Rehearsal
Twin & Epistemic Memory Layer). All liquid volumes are represented in tenths of a microliter
(`0.1 uL`) so deck + barrel volume conservation, solute conservation, well-capacity bounds,
dead-volume reserves, bidirectional concentration monotonicity (`concTolPermille = 1`),
rusty-SOP epoch checks, and 4-way causal attribution are decidable without rounding.
-/
namespace LabRehearsalLean

structure RegimeViolation where
  rule   : String
  detail : String
  deriving DecidableEq, Repr

def firstViolation : List (Bool × RegimeViolation) → Option RegimeViolation
  | [] => none
  | (true, _) :: rest => firstViolation rest
  | (false, v) :: _ => some v

@[simp] theorem firstViolation_nil : firstViolation [] = none := rfl

@[simp] theorem firstViolation_cons (b : Bool) (v : RegimeViolation)
    (rest : List (Bool × RegimeViolation)) :
    firstViolation ((b, v) :: rest) = none ↔ b = true ∧ firstViolation rest = none := by
  cases b <;> simp [firstViolation]

theorem firstViolation_none_iff (checks : List (Bool × RegimeViolation)) :
    firstViolation checks = none ↔ ∀ p ∈ checks, p.1 = true := by
  induction checks with
  | nil => simp [firstViolation]
  | cons hd tl ih =>
    rcases hd with ⟨b, v⟩
    cases b with
    | false => simp [firstViolation]
    | true  => simp [firstViolation, ih]

/-! ## 1. Stateful Deck + Barrel Twin, Conservation & Bidirectional Concentration Invariants -/

/-- Concentration rounding tolerance in permille (`1 / 1000 = 0.1%`, aligned with Python `CONC_TOL = 1e-3`). -/
def concTolPermille : Nat := 1

/-- Historical solute-to-volume concentration snapshot recorded on a mounted tip. -/
structure ConcSnapshot where
  vol    : Nat
  solute : Nat
  deriving DecidableEq, Repr

/-- State of an individual well on the rehearsal deck (tenths of uL `0.1 uL`). -/
structure WellState where
  wellId         : Nat
  vol            : Nat
  cap            : Nat
  deadVol        : Nat
  soluteAmt      : Nat
  hasBuffer      : Bool
  hasSample      : Bool
  frozen         : Bool
  sealed         : Bool
  isWaste        : Bool := false
  isReagentStock : Bool := false
  deriving DecidableEq, Repr

abbrev DeckWell := WellState

/-- Stateful pipette mount tracking both barrel contents (`pipVol`, `pipSolute`) and carryover history. -/
inductive TipStatus where
  | noTip
  | cleanTip
  | usedTip
      (pipVol : Nat)
      (pipSolute : Nat)
      (lastVol : Nat)
      (lastSolute : Nat)
      (snapshots : List ConcSnapshot)
      (touchedBuffer : Bool)
      (touchedSample : Bool)
  deriving DecidableEq, Repr

def TipStatus.vol : TipStatus → Nat
  | .noTip => 0
  | .cleanTip => 0
  | .usedTip pv _ _ _ _ _ _ => pv

def TipStatus.solute : TipStatus → Nat
  | .noTip => 0
  | .cleanTip => 0
  | .usedTip _ ps _ _ _ _ _ => ps

/-- Well-formed barrel invariant: an empty pipette barrel holds zero solute mass. -/
def TipWellFormed (t : TipStatus) : Prop :=
  t.vol = 0 → t.solute = 0

structure DeckState where
  wells        : List WellState
  tip          : TipStatus
  pipMin       : Nat
  pipMax       : Nat
  failedHashes : List Nat
  deriving DecidableEq, Repr

/-- Primitive wet-lab rehearsal step (including barrel `aspirate` & `dispense` for multi-dispense). -/
inductive RehearsalStep where
  | pickTip
  | dropTip
  | aspirate (srcId vol : Nat)
  | dispense (dstId vol : Nat) (airDispense : Bool)
  | transfer (srcId dstId vol : Nat)
  | mix (wellId vol reps : Nat)
  | incubate (wellId tempC durSec : Nat)
  | sealWell (wellId : Nat)
  | thawWell (wellId : Nat)
  deriving DecidableEq, Repr

def findWell (wid : Nat) : List WellState → Option WellState
  | [] => none
  | w :: ws => if w.wellId = wid then some w else findWell wid ws

def updateWell (wid : Nat) (f : WellState → WellState) : List WellState → List WellState
  | [] => []
  | w :: ws => if w.wellId = wid then f w :: ws else w :: updateWell wid f ws

def totalWellsVol : List WellState → Nat
  | [] => 0
  | w :: ws => w.vol + totalWellsVol ws

def totalWellsSolute : List WellState → Nat
  | [] => 0
  | w :: ws => w.soluteAmt + totalWellsSolute ws

/-- Check that target well does not exceed any prior diluted concentration (`curr_c <= prev_c * 1.001`). -/
def snapshotAllowsWell (sn : ConcSnapshot) (w : WellState) : Bool :=
  decide (sn.solute = 0 ∨ sn.vol = 0 ∨ w.vol = 0 ∨
          w.soluteAmt * sn.vol * 1000 ≤ sn.solute * w.vol * (1000 + concTolPermille))

/-- Check that tip's most recent solute concentration does not jump down into a pre-diluted well (`tip_c <= curr_c * 1.001`). -/
def lastConcAllowsWell (lVol lSol : Nat) (w : WellState) : Bool :=
  decide (lSol = 0 ∨ lVol = 0 ∨
          (0 < w.vol ∧ lSol * w.vol * 1000 ≤ w.soluteAmt * lVol * (1000 + concTolPermille)))

/-- Bidirectional lineage and concentration safety check on `aspirate` / `mix` / `transfer` source. -/
def tipMayEnterWell (t : TipStatus) (w : WellState) : Bool :=
  match t with
  | .noTip => false
  | .cleanTip => true
  | .usedTip _ _ lVol lSol snaps tBuf tSamp =>
    let classOK := (!tSamp || w.hasSample) && (!tBuf || w.hasBuffer)
    let snapsOK := snaps.all (fun sn => snapshotAllowsWell sn w)
    let lastOK  := lastConcAllowsWell lVol lSol w
    classOK && snapsOK && lastOK

/-- Submerged vs air-dispense contamination check on `dispense` / `transfer` destination. -/
def tipMayDispenseWell (t : TipStatus) (w : WellState) (airDispense : Bool) : Bool :=
  match t with
  | .noTip => false
  | .cleanTip => true
  | .usedTip _ pSol _ _ _ tBuf tSamp =>
    if airDispense || w.isWaste then true
    else if w.isReagentStock then
      (!tSamp || w.hasSample) && (!tBuf || w.hasBuffer)
    else if w.vol == 0 then true
    else
      !(tSamp && pSol == 0 && !w.hasSample)

def calcMovedSolute (sol v totalVol : Nat) : Nat :=
  if totalVol = 0 then 0 else (sol * v) / totalVol

def takeFromWell (v : Nat) (w : WellState) : WellState :=
  if w.vol - v = 0 then
    { w with vol := 0, soluteAmt := 0, hasBuffer := false, hasSample := false }
  else
    { w with vol := w.vol - v, soluteAmt := w.soluteAmt - calcMovedSolute w.soluteAmt v w.vol }

def addBarrelToWell (v givenSol : Nat) (pipHasBuf pipHasSamp touchBuf touchSamp airDispense : Bool)
    (w : WellState) : WellState :=
  let newBuf := w.hasBuffer || pipHasBuf || (!airDispense && touchBuf)
  let newSamp := w.hasSample || pipHasSamp || (!airDispense && touchSamp)
  { w with
    vol := w.vol + v,
    soluteAmt := w.soluteAmt + givenSol,
    hasBuffer := newBuf,
    hasSample := newSamp }

def addToWell (src : WellState) (v : Nat) (touchBuf touchSamp : Bool) (w : WellState) : WellState :=
  let movedSol := calcMovedSolute src.soluteAmt v src.vol
  { w with
    vol := w.vol + v,
    soluteAmt := w.soluteAmt + movedSol,
    hasBuffer := w.hasBuffer || src.hasBuffer || touchBuf,
    hasSample := w.hasSample || src.hasSample || touchSamp }

def tipTouchFlags : TipStatus → Bool × Bool
  | .noTip => (false, false)
  | .cleanTip => (false, false)
  | .usedTip _ _ _ _ _ tb ts => (tb, ts)

def tipSnapshots : TipStatus → List ConcSnapshot
  | .noTip => []
  | .cleanTip => []
  | .usedTip _ _ _ _ snaps _ _ => snaps

def stepTipAfterAspirate (t : TipStatus) (src : WellState) (v movedSol : Nat) : TipStatus :=
  let (tb, ts) := tipTouchFlags t
  let snaps := tipSnapshots t
  let newSnaps := if src.vol > 0 then snaps ++ [{ vol := src.vol, solute := src.soluteAmt }] else snaps
  .usedTip (t.vol + v) (t.solute + movedSol) src.vol src.soluteAmt newSnaps
    (tb || src.hasBuffer) (ts || src.hasSample)

def stepTipAfterDispense (t : TipStatus) (dstAfter : WellState) (v givenSol : Nat)
    (airDispense : Bool) : TipStatus :=
  let newPv := t.vol - v
  let newPs := t.solute - givenSol
  match t with
  | .noTip => .noTip
  | .cleanTip =>
    if airDispense then
      .usedTip newPv newPs 0 0 [] false false
    else
      .usedTip newPv newPs dstAfter.vol dstAfter.soluteAmt
        [{ vol := dstAfter.vol, solute := dstAfter.soluteAmt }]
        dstAfter.hasBuffer dstAfter.hasSample
  | .usedTip _ _ lVol lSol snaps tb ts =>
    if airDispense then
      .usedTip newPv newPs lVol lSol snaps tb ts
    else
      .usedTip newPv newPs dstAfter.vol dstAfter.soluteAmt
        (snaps ++ [{ vol := dstAfter.vol, solute := dstAfter.soluteAmt }])
        (tb || dstAfter.hasBuffer) (ts || dstAfter.hasSample)

def stepTipAfterTransfer (t : TipStatus) (src dstAfter : WellState) : TipStatus :=
  let (tb, ts) := tipTouchFlags t
  let snaps0 := tipSnapshots t
  let snaps1 := if src.vol > 0 then snaps0 ++ [{ vol := src.vol, solute := src.soluteAmt }] else snaps0
  let snaps2 := snaps1 ++ [{ vol := dstAfter.vol, solute := dstAfter.soluteAmt }]
  .usedTip 0 0 dstAfter.vol dstAfter.soluteAmt snaps2
    (tb || src.hasBuffer || dstAfter.hasBuffer)
    (ts || src.hasSample || dstAfter.hasSample)

def stepTipAfterMix (t : TipStatus) (wAfter : WellState) : TipStatus :=
  let (tb, ts) := tipTouchFlags t
  let snaps := tipSnapshots t
  .usedTip t.vol t.solute wAfter.vol wAfter.soluteAmt
    (snaps ++ [{ vol := wAfter.vol, solute := wAfter.soluteAmt }])
    (tb || wAfter.hasBuffer) (ts || wAfter.hasSample)

def checkDeckStep (s : DeckState) (st : RehearsalStep) : Option RegimeViolation :=
  match st with
  | .pickTip =>
    if s.tip == .noTip then none
    else some { rule := "pick_tip_requires_empty_mount",
                detail := "cannot pick_up_tip while a tip is already mounted" }
  | .dropTip =>
    firstViolation
      [ (decide (s.tip != .noTip),
          { rule := "drop_tip_requires_mounted_tip",
            detail := "cannot drop_tip when no tip is mounted" }),
        (decide (s.tip.vol = 0),
          { rule := "drop_tip_requires_empty_barrel",
            detail := "cannot drop_tip with undispensed liquid remaining in barrel" }) ]
  | .aspirate srcId v =>
    match findWell srcId s.wells with
    | some src =>
      firstViolation
        [ (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { rule := "pipette_volume_range",
              detail := "aspirate volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (s.tip.vol + v ≤ s.pipMax),
            { rule := "pipette_barrel_capacity",
              detail := "combined barrel volume exceeds pipMax" }),
          (decide (!src.frozen),
            { rule := "thawed_before_pipetting",
              detail := "cannot aspirate from a frozen container" }),
          (decide (!src.sealed),
            { rule := "unsealed_before_pipetting",
              detail := "cannot aspirate through a sealed plate" }),
          (decide (!src.isWaste),
            { rule := "no_aspirate_from_waste",
              detail := "aspirating from a designated waste container is forbidden" }),
          (tipMayEnterWell s.tip src,
            { rule := "no_tip_cross_contamination",
              detail := "used tip violates reagent lineage or bidirectional concentration order" }),
          (decide (src.deadVol + v ≤ src.vol),
            { rule := "enough_recoverable_volume",
              detail := "aspiration underflows source volume or dead-volume reserve" }) ]
    | none =>
      some { rule := "known_well_id",
             detail := "aspirate references an unknown well ID" }
  | .dispense dstId v airDispense =>
    match findWell dstId s.wells with
    | some dst =>
      firstViolation
        [ (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { rule := "pipette_volume_range",
              detail := "dispense volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (s.tip != .noTip),
            { rule := "tip_present",
              detail := "dispense requires a mounted tip" }),
          (decide (v ≤ s.tip.vol),
            { rule := "enough_pipette_liquid",
              detail := "dispense volume exceeds liquid held in pipette barrel" }),
          (decide (!dst.frozen),
            { rule := "thawed_before_pipetting",
              detail := "cannot dispense into a frozen container" }),
          (decide (!dst.sealed),
            { rule := "unsealed_before_pipetting",
              detail := "cannot dispense through a sealed plate" }),
          (tipMayDispenseWell s.tip dst airDispense,
            { rule := "no_tip_cross_contamination",
              detail := "submerged dispense contaminates stock or carries foreign residue" }),
          (decide (dst.vol + v ≤ dst.cap),
            { rule := "no_well_overfill",
              detail := "dispense exceeds destination well capacity" }) ]
    | none =>
      some { rule := "known_well_id",
             detail := "dispense references an unknown well ID" }
  | .transfer srcId dstId v =>
    match findWell srcId s.wells, findWell dstId s.wells with
    | some src, some dst =>
      firstViolation
        [ (decide (srcId ≠ dstId),
            { rule := "distinct_transfer_wells",
              detail := "transfer source and destination must be distinct wells" }),
          (decide (s.tip.vol = 0),
            { rule := "transfer_requires_empty_barrel",
              detail := "atomic transfer requires an empty barrel" }),
          (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { rule := "pipette_volume_range",
              detail := "transfer volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (!src.frozen && !dst.frozen),
            { rule := "thawed_before_pipetting",
              detail := "cannot aspirate from or dispense into a frozen container" }),
          (decide (!src.sealed && !dst.sealed),
            { rule := "unsealed_before_pipetting",
              detail := "cannot pipette through a sealed plate" }),
          (decide (!src.isWaste),
            { rule := "no_aspirate_from_waste",
              detail := "aspirating from a designated waste container is forbidden" }),
          (tipMayEnterWell s.tip src,
            { rule := "no_tip_cross_contamination",
              detail := "used tip violates reagent lineage or serial-dilution concentration order" }),
          (tipMayDispenseWell (stepTipAfterAspirate s.tip src v (calcMovedSolute src.soluteAmt v src.vol)) dst false,
            { rule := "no_dispense_cross_contamination",
              detail := "transfer dispense would contaminate destination stock or well" }),
          (decide (src.deadVol + v ≤ src.vol),
            { rule := "enough_recoverable_volume",
              detail := "aspiration underflows source volume or dead-volume reserve" }),
          (decide (dst.vol + v ≤ dst.cap),
            { rule := "no_well_overfill",
              detail := "dispense exceeds destination well capacity" }) ]
    | _, _ =>
      some { rule := "known_well_id",
             detail := "transfer references an unknown well ID" }
  | .mix wid v reps =>
    match findWell wid s.wells with
    | some w =>
      firstViolation
        [ (decide (0 < reps),
            { rule := "positive_mix_reps",
              detail := "mix repetitions must be >= 1" }),
          (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { rule := "mix_barrel_volume_range",
              detail := "mix volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (s.tip.vol + v ≤ s.pipMax),
            { rule := "mix_combined_barrel_capacity",
              detail := "mix stroke plus held barrel volume exceeds pipMax" }),
          (decide (!w.frozen && !w.sealed),
            { rule := "mix_open_thawed_well",
              detail := "cannot mix a frozen or sealed well" }),
          (decide (!w.isWaste),
            { rule := "no_aspirate_from_waste",
              detail := "mixing a designated waste container is forbidden" }),
          (tipMayEnterWell s.tip w,
            { rule := "no_mix_cross_contamination",
              detail := "used tip would cross-contaminate target well during mix" }),
          (decide (w.deadVol + v ≤ w.vol),
            { rule := "mix_sufficient_well_volume",
              detail := "mix volume exceeds recoverable liquid in well" }) ]
    | none =>
      some { rule := "known_well_id",
             detail := "mix references an unknown well ID" }
  | .incubate wid tempC durSec =>
    match findWell wid s.wells with
    | some w =>
      firstViolation
        [ (decide (0 < durSec ∧ 4 ≤ tempC ∧ tempC ≤ 98),
            { rule := "incubate_temp_duration_bounds",
              detail := "incubation requires durSec > 0 and temperature in [4, 98] C" }),
          (decide (!w.frozen),
            { rule := "thaw_before_incubate",
              detail := "frozen container must be thawed before incubation" }),
          (decide (tempC < 80 ∨ w.sealed = true),
            { rule := "high_temp_requires_seal",
              detail := "incubation >= 80 C requires a sealed plate to prevent evaporation" }) ]
    | none =>
      some { rule := "known_well_id",
             detail := "incubate references an unknown well ID" }
  | .sealWell wid =>
    match findWell wid s.wells with
    | some w =>
      if !w.sealed then none
      else some { rule := "not_already_sealed",
                  detail := "well/plate is already sealed" }
    | none =>
      some { rule := "known_well_id",
             detail := "seal references an unknown well ID" }
  | .thawWell wid =>
    match findWell wid s.wells with
    | some w =>
      if w.frozen then none
      else some { rule := "thaw_requires_frozen",
                  detail := "redundant thawWell on an already-thawed container" }
    | none =>
      some { rule := "known_well_id",
             detail := "thaw references an unknown well ID" }

def applyDeckStep (s : DeckState) (st : RehearsalStep) : DeckState :=
  match st with
  | .pickTip => { s with tip := .cleanTip }
  | .dropTip => { s with tip := .noTip }
  | .aspirate srcId v =>
    match findWell srcId s.wells with
    | some src =>
      let movedSol := calcMovedSolute src.soluteAmt v src.vol
      let w1 := updateWell srcId (takeFromWell v) s.wells
      { s with wells := w1, tip := stepTipAfterAspirate s.tip src v movedSol }
    | none => s
  | .dispense dstId v airDispense =>
    match findWell dstId s.wells with
    | some dst =>
      let givenSol := calcMovedSolute s.tip.solute v s.tip.vol
      let (tb, ts) := tipTouchFlags s.tip
      let pipHasSamp := givenSol > 0
      let pipHasBuf := v > givenSol || (tb && !ts)
      let w1 := updateWell dstId (addBarrelToWell v givenSol pipHasBuf pipHasSamp tb ts airDispense) s.wells
      let dstAfter := (findWell dstId w1).getD dst
      { s with wells := w1, tip := stepTipAfterDispense s.tip dstAfter v givenSol airDispense }
    | none => s
  | .transfer srcId dstId v =>
    match findWell srcId s.wells, findWell dstId s.wells with
    | some src, some _ =>
      let (tb, ts) := tipTouchFlags s.tip
      let w1 := updateWell srcId (takeFromWell v) s.wells
      let w2 := updateWell dstId (addToWell src v tb ts) w1
      let dstAfter := (findWell dstId w2).getD src
      { s with wells := w2, tip := stepTipAfterTransfer s.tip src dstAfter }
    | _, _ => s
  | .mix wid _ _ =>
    match findWell wid s.wells with
    | some w =>
      let (tb, ts) := tipTouchFlags s.tip
      let wAfter : WellState := { w with hasBuffer := w.hasBuffer || tb, hasSample := w.hasSample || ts }
      let w1 := updateWell wid (fun x => { x with hasBuffer := x.hasBuffer || tb, hasSample := x.hasSample || ts }) s.wells
      { s with wells := w1, tip := stepTipAfterMix s.tip wAfter }
    | none => s
  | .incubate _ _ _ => s
  | .sealWell wid => { s with wells := updateWell wid (fun w => { w with sealed := true }) s.wells }
  | .thawWell wid => { s with wells := updateWell wid (fun w => { w with frozen := false }) s.wells }

def wellIdsUnique : List WellState → Bool
  | [] => true
  | w :: ws => (findWell w.wellId ws).isNone && wellIdsUnique ws

def initDeckOK (s : DeckState) (protoHash : Nat) : Option RegimeViolation :=
  firstViolation
    [ (decide (protoHash ∉ s.failedHashes),
        { rule := "episodic_recall_fast_deny",
          detail := "protocol hash matches a previously failed run in memory/runs.jsonl" }),
      (decide (s.tip == .noTip),
        { rule := "initial_mount_empty",
          detail := "initial deck state must start with no tip mounted" }),
      (wellIdsUnique s.wells,
        { rule := "unique_well_ids",
          detail := "initial deck contains duplicate well IDs" }),
      (s.wells.all (fun w => decide (w.vol ≤ w.cap ∧ w.deadVol ≤ w.cap ∧ (w.vol = 0 → w.soluteAmt = 0))),
        { rule := "initial_state_within_capacity",
          detail := "initial deck state violates 0 <= vol <= cap or empty-well zero-solute" }),
      (decide (0 < s.pipMin ∧ s.pipMin ≤ s.pipMax),
        { rule := "valid_pipette_spec",
          detail := "pipette specification violates 0 < pipMin <= pipMax" }) ]

def runRehearsalSteps (s : DeckState) : List RehearsalStep → Except RegimeViolation DeckState
  | [] => .ok s
  | st :: rest =>
    match checkDeckStep s st with
    | some v => .error v
    | none   => runRehearsalSteps (applyDeckStep s st) rest

def checkRehearsal (s : DeckState) (protoHash : Nat) (steps : List RehearsalStep) :
    Except RegimeViolation DeckState :=
  match initDeckOK s protoHash with
  | some v => .error v
  | none   =>
    match runRehearsalSteps s steps with
    | .error v => .error v
    | .ok sEnd =>
      if sEnd.tip == .noTip then .ok sEnd
      else .error { rule := "tip_dropped_at_end",
                    detail := "protocol finished with a tip still mounted on the pipette" }

/-! ### Helper Lemmas on Wells, Arithmetic, and Barrel Invariants -/

theorem calcMovedSolute_le (sol v totalVol : Nat) (hv : v ≤ totalVol) :
    calcMovedSolute sol v totalVol ≤ sol := by
  unfold calcMovedSolute
  split
  · exact Nat.zero_le _
  · exact Nat.div_le_of_le_mul (by
      calc sol * v ≤ sol * totalVol := Nat.mul_le_mul_left sol hv
           _       = totalVol * sol := Nat.mul_comm sol totalVol)

theorem calcMovedSolute_eq_self (sol totalVol : Nat) (hpos : 0 < totalVol) :
    calcMovedSolute sol totalVol totalVol = sol := by
  unfold calcMovedSolute
  have hz : ¬(totalVol = 0) := Nat.ne_of_gt hpos
  simp [hz, Nat.mul_div_cancel sol hpos]

@[simp] theorem stepTipAfterAspirate_vol (t : TipStatus) (src : WellState) (v ms : Nat) :
    (stepTipAfterAspirate t src v ms).vol = t.vol + v := rfl

@[simp] theorem stepTipAfterAspirate_solute (t : TipStatus) (src : WellState) (v ms : Nat) :
    (stepTipAfterAspirate t src v ms).solute = t.solute + ms := rfl

@[simp] theorem stepTipAfterDispense_vol (t : TipStatus) (dstAfter : WellState) (v gs : Nat)
    (air : Bool) (ht : t ≠ .noTip) :
    (stepTipAfterDispense t dstAfter v gs air).vol = t.vol - v := by
  cases t with
  | noTip => exact absurd rfl ht
  | cleanTip => cases air <;> rfl
  | usedTip _ _ _ _ _ _ _ => cases air <;> rfl

@[simp] theorem stepTipAfterDispense_solute (t : TipStatus) (dstAfter : WellState) (v gs : Nat)
    (air : Bool) (ht : t ≠ .noTip) :
    (stepTipAfterDispense t dstAfter v gs air).solute = t.solute - gs := by
  cases t with
  | noTip => exact absurd rfl ht
  | cleanTip => cases air <;> rfl
  | usedTip _ _ _ _ _ _ _ => cases air <;> rfl

@[simp] theorem stepTipAfterTransfer_vol (t : TipStatus) (src dstAfter : WellState) :
    (stepTipAfterTransfer t src dstAfter).vol = 0 := rfl

@[simp] theorem stepTipAfterTransfer_solute (t : TipStatus) (src dstAfter : WellState) :
    (stepTipAfterTransfer t src dstAfter).solute = 0 := rfl

@[simp] theorem stepTipAfterMix_vol (t : TipStatus) (w : WellState) :
    (stepTipAfterMix t w).vol = t.vol := rfl

@[simp] theorem stepTipAfterMix_solute (t : TipStatus) (w : WellState) :
    (stepTipAfterMix t w).solute = t.solute := rfl

@[simp] theorem takeFromWell_wellId (v : Nat) (w : WellState) :
    (takeFromWell v w).wellId = w.wellId := by
  unfold takeFromWell
  split <;> rfl

@[simp] theorem takeFromWell_cap (v : Nat) (w : WellState) :
    (takeFromWell v w).cap = w.cap := by
  unfold takeFromWell
  split <;> rfl

@[simp] theorem takeFromWell_vol (v : Nat) (w : WellState) :
    (takeFromWell v w).vol = w.vol - v := by
  unfold takeFromWell
  split
  · next h => simp [h]
  · rfl

theorem takeFromWell_solute (v : Nat) (w : WellState) (hv : v ≤ w.vol)
    (hwz : w.vol = 0 → w.soluteAmt = 0) :
    (takeFromWell v w).soluteAmt + calcMovedSolute w.soluteAmt v w.vol = w.soluteAmt := by
  unfold takeFromWell
  split
  · next hz =>
    have heq : v = w.vol := by omega
    subst heq
    by_cases hw0 : w.vol = 0
    · have hs0 := hwz hw0
      simp [hw0, hs0, calcMovedSolute]
    · have hpos : 0 < w.vol := Nat.pos_of_ne_zero hw0
      simp [calcMovedSolute_eq_self w.soluteAmt w.vol hpos]
  · have hle := calcMovedSolute_le w.soluteAmt v w.vol hv
    simp only
    omega

theorem findWell_update_ne (a b : Nat) (f : WellState → WellState)
    (hf : ∀ w, (f w).wellId = w.wellId) (hne : a ≠ b) :
    ∀ ws, findWell b (updateWell a f ws) = findWell b ws
  | [] => rfl
  | w :: ws => by
    by_cases hw : w.wellId = a
    · simp [updateWell, findWell, hw, hf, hne]
    · by_cases hbw : w.wellId = b
      · have hba : b ≠ a := Ne.symm hne
        simp [updateWell, findWell, hbw, hba]
      · simp [updateWell, findWell, hw, hbw, findWell_update_ne a b f hf hne ws]

theorem totalWellsVol_update (wid : Nat) (f : WellState → WellState) (w0 : WellState) :
    ∀ ws, findWell wid ws = some w0 →
      totalWellsVol (updateWell wid f ws) + w0.vol = totalWellsVol ws + (f w0).vol
  | [], h => by simp [findWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findWell, hw] at h
      subst h
      simp [updateWell, hw, totalWellsVol]
      omega
    · simp [findWell, hw] at h
      have ih := totalWellsVol_update wid f w0 ws h
      simp [updateWell, hw, totalWellsVol]
      omega

theorem totalWellsSolute_update (wid : Nat) (f : WellState → WellState) (w0 : WellState) :
    ∀ ws, findWell wid ws = some w0 →
      totalWellsSolute (updateWell wid f ws) + w0.soluteAmt = totalWellsSolute ws + (f w0).soluteAmt
  | [], h => by simp [findWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findWell, hw] at h
      subst h
      simp [updateWell, hw, totalWellsSolute]
      omega
    · simp [findWell, hw] at h
      have ih := totalWellsSolute_update wid f w0 ws h
      simp [updateWell, hw, totalWellsSolute]
      omega

theorem mem_updateWell (wid : Nat) (f : WellState → WellState) (x : WellState) :
    ∀ ws, x ∈ updateWell wid f ws → x ∈ ws ∨ ∃ w0, findWell wid ws = some w0 ∧ x = f w0
  | [], h => by simp [updateWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [updateWell, findWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inr rfl
      · exact Or.inl (Or.inr hmem)
    · simp [updateWell, findWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inl (Or.inl rfl)
      · rcases mem_updateWell wid f x ws hmem with h1 | ⟨w0, hf0, rfl⟩
        · exact Or.inl (Or.inr h1)
        · exact Or.inr ⟨w0, hf0, rfl⟩

theorem findWell_mem {wid : Nat} {w0 : WellState} :
    ∀ {ws}, findWell wid ws = some w0 → w0 ∈ ws
  | [], h => by simp [findWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findWell, hw] at h; subst h; simp
    · simp [findWell, hw] at h; exact List.mem_cons_of_mem w (findWell_mem h)

/-! ### Deck + Barrel Volume Conservation Theorems -/

/-- Single-step deck + barrel conservation across all 9 primitives (including `aspirate` & `dispense`). -/
theorem step_conserves_deck_and_barrel (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) :
    totalWellsVol (applyDeckStep s st).wells + (applyDeckStep s st).tip.vol =
      totalWellsVol s.wells + s.tip.vol := by
  cases st with
  | pickTip =>
    simp only [checkDeckStep] at hok
    by_cases ht : s.tip == .noTip
    · have heq : s.tip = .noTip := eq_of_beq ht
      simp [applyDeckStep, heq, TipStatus.vol]
    · simp [ht] at hok
  | dropTip =>
    simp only [checkDeckStep, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    rcases hok with ⟨_, hvol0⟩
    simp only [applyDeckStep]
    rw [hvol0]
    rfl
  | aspirate srcId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      simp only [hsrc, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, _, _, _, _, _, hen⟩
      simp only [applyDeckStep, hsrc, stepTipAfterAspirate_vol]
      have h1 := totalWellsVol_update srcId (takeFromWell v) src s.wells hsrc
      rw [takeFromWell_vol] at h1
      omega
  | dispense dstId v air =>
    simp only [checkDeckStep] at hok
    cases hdst : findWell dstId s.wells with
    | none => simp [hdst] at hok
    | some dst =>
      simp only [hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, htip, hvle, _, _, _, _⟩
      have hne : s.tip ≠ .noTip := by
        intro hc; rw [hc] at htip; simp at htip
      simp only [applyDeckStep, hdst, stepTipAfterDispense_vol _ _ _ _ _ hne]
      have h1 := totalWellsVol_update dstId
        (addBarrelToWell v (calcMovedSolute s.tip.solute v s.tip.vol)
          (v > calcMovedSolute s.tip.solute v s.tip.vol || ((tipTouchFlags s.tip).1 && !(tipTouchFlags s.tip).2))
          (calcMovedSolute s.tip.solute v s.tip.vol > 0)
          (tipTouchFlags s.tip).1 (tipTouchFlags s.tip).2 air) dst s.wells hdst
      simp only [addBarrelToWell] at h1
      omega
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, htv0, _, _, _, _, _, _, hen, _⟩
        simp only [applyDeckStep, hsrc, hdst, stepTipAfterTransfer_vol]
        have h1 := totalWellsVol_update srcId (takeFromWell v) src s.wells hsrc
        have hdst2 : findWell dstId (updateWell srcId (takeFromWell v) s.wells) = some dst := by
          rw [findWell_update_ne srcId dstId (takeFromWell v) (takeFromWell_wellId v) hne]
          exact hdst
        have h2 := totalWellsVol_update dstId (addToWell src v (tipTouchFlags s.tip).1 (tipTouchFlags s.tip).2)
                    dst (updateWell srcId (takeFromWell v) s.wells) hdst2
        rw [takeFromWell_vol] at h1
        simp only [addToWell] at h2
        omega
  | mix wid v reps =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      simp only [applyDeckStep, hfw, stepTipAfterMix_vol]
      have hup := totalWellsVol_update wid
        (fun x => { x with hasBuffer := x.hasBuffer || (tipTouchFlags s.tip).1,
                           hasSample := x.hasSample || (tipTouchFlags s.tip).2 }) w s.wells hfw
      simp at hup
      omega
  | incubate wid tempC durSec => rfl
  | sealWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsVol_update wid (fun x => { x with sealed := true }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega
  | thawWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsVol_update wid (fun x => { x with frozen := false }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega

/-- Multi-step deck + barrel conservation: `totalWellsVol + tip.vol` is an exact invariant of `runRehearsalSteps`. -/
theorem runRehearsalSteps_conserves_deck_and_barrel (s sEnd : DeckState) (steps : List RehearsalStep)
    (hrun : runRehearsalSteps s steps = .ok sEnd) :
    totalWellsVol sEnd.wells + sEnd.tip.vol = totalWellsVol s.wells + s.tip.vol := by
  induction steps generalizing s with
  | nil =>
    simp [runRehearsalSteps] at hrun
    subst hrun
    rfl
  | cons st rest ih =>
    simp only [runRehearsalSteps] at hrun
    cases hck : checkDeckStep s st with
    | some v => simp [hck] at hrun
    | none =>
      simp only [hck] at hrun
      rw [ih (applyDeckStep s st) hrun, step_conserves_deck_and_barrel s st hck]

theorem runRehearsalSteps_conserves (s sEnd : DeckState) (steps : List RehearsalStep)
    (hinitTip : s.tip = .noTip) (hendTip : sEnd.tip = .noTip)
    (hrun : runRehearsalSteps s steps = .ok sEnd) :
    totalWellsVol sEnd.wells = totalWellsVol s.wells := by
  have h := runRehearsalSteps_conserves_deck_and_barrel s sEnd steps hrun
  simp [hinitTip, hendTip, TipStatus.vol] at h
  exact h

/-! ### Solute Conservation & Well Capacity Preservation Theorems -/

def AllWellsFit (ws : List WellState) : Prop := ∀ w ∈ ws, w.vol ≤ w.cap

def AllWellsZeroEmptySolute (ws : List WellState) : Prop :=
  ∀ w ∈ ws, w.vol = 0 → w.soluteAmt = 0

theorem step_preserves_pipMin (s : DeckState) (st : RehearsalStep) :
    (applyDeckStep s st).pipMin = s.pipMin := by
  cases st <;> simp only [applyDeckStep]
  · cases findWell _ s.wells <;> rfl
  · cases findWell _ s.wells <;> rfl
  · cases findWell _ s.wells with
    | none => rfl
    | some _ => cases findWell _ s.wells <;> rfl
  · cases findWell _ s.wells <;> rfl

theorem step_preserves_zero_empty_solute (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) (hpmin : 0 < s.pipMin)
    (hz : AllWellsZeroEmptySolute s.wells) :
    AllWellsZeroEmptySolute (applyDeckStep s st).wells := by
  cases st with
  | pickTip => exact hz
  | dropTip => exact hz
  | incubate _ _ _ => exact hz
  | sealWell wid =>
    intro x hx hx0
    rcases mem_updateWell wid _ x s.wells hx with hm | ⟨w0, hfw, rfl⟩
    · exact hz x hm hx0
    · exact hz w0 (findWell_mem hfw) hx0
  | thawWell wid =>
    intro x hx hx0
    rcases mem_updateWell wid _ x s.wells hx with hm | ⟨w0, hfw, rfl⟩
    · exact hz x hm hx0
    · exact hz w0 (findWell_mem hfw) hx0
  | mix wid _ _ =>
    simp only [applyDeckStep]
    cases hfw : findWell wid s.wells with
    | none => exact hz
    | some w =>
      intro x hx hx0
      rcases mem_updateWell wid _ x s.wells hx with hm | ⟨w0, hfw0, rfl⟩
      · exact hz x hm hx0
      · exact hz w0 (findWell_mem hfw0) hx0
  | aspirate srcId v =>
    simp only [applyDeckStep]
    cases hsrc : findWell srcId s.wells with
    | none => exact hz
    | some src =>
      intro x hx hx0
      rcases mem_updateWell srcId (takeFromWell v) x s.wells hx with hm | ⟨w0, hfw0, rfl⟩
      · exact hz x hm hx0
      · unfold takeFromWell at hx0 ⊢
        split at hx0
        · next hb => simp [hb]
        · next hnb => simp at hx0; exact absurd hx0 hnb
  | dispense dstId v air =>
    simp only [checkDeckStep] at hok
    cases hdst : findWell dstId s.wells with
    | none => simp [hdst] at hok
    | some dst =>
      simp only [hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨⟨hvmin, _⟩, _, _, _, _, _, _⟩
      simp only [applyDeckStep, hdst]
      intro x hx hx0
      rcases mem_updateWell dstId _ x s.wells hx with hm | ⟨w0, hfw0, rfl⟩
      · exact hz x hm hx0
      · simp [addBarrelToWell] at hx0
        omega
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, _, ⟨hvmin, _⟩, _, _, _, _, _, _, _⟩
        simp only [applyDeckStep, hsrc, hdst]
        intro x hx hx0
        rcases mem_updateWell dstId _ x _ hx with hx1 | ⟨w0, hfw0, rfl⟩
        · rcases mem_updateWell srcId (takeFromWell v) x s.wells hx1 with hm | ⟨w1, hfw1, rfl⟩
          · exact hz x hm hx0
          · unfold takeFromWell at hx0 ⊢
            split at hx0
            · next hb => simp [hb]
            · next hnb => simp at hx0; exact absurd hx0 hnb
        · simp [addToWell] at hx0
          omega

theorem step_preserves_tip_well_formed (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) (hpmin : 0 < s.pipMin) (htwf : TipWellFormed s.tip) :
    TipWellFormed (applyDeckStep s st).tip := by
  cases st with
  | pickTip => intro _; rfl
  | dropTip => intro _; rfl
  | incubate _ _ _ => exact htwf
  | sealWell _ => exact htwf
  | thawWell _ => exact htwf
  | mix wid _ _ =>
    simp only [applyDeckStep]
    cases findWell wid s.wells with
    | none => exact htwf
    | some w =>
      intro hv0
      simp only [stepTipAfterMix_vol] at hv0
      simp only [stepTipAfterMix_solute]
      exact htwf hv0
  | aspirate srcId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      simp only [hsrc, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨⟨hvmin, _⟩, _, _, _, _, _, _⟩
      simp only [applyDeckStep, hsrc]
      intro hv0
      simp only [stepTipAfterAspirate_vol] at hv0
      omega
  | dispense dstId v air =>
    simp only [checkDeckStep] at hok
    cases hdst : findWell dstId s.wells with
    | none => simp [hdst] at hok
    | some dst =>
      simp only [hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨⟨hvmin, _⟩, htip, hvle, _, _, _, _⟩
      have hne : s.tip ≠ .noTip := by
        intro hc; rw [hc] at htip; simp at htip
      have htvpos : 0 < s.tip.vol := by omega
      simp only [applyDeckStep, hdst]
      intro hv0
      rw [stepTipAfterDispense_vol _ _ _ _ _ hne] at hv0
      rw [stepTipAfterDispense_solute _ _ _ _ _ hne]
      have heq : s.tip.vol = v := by omega
      rw [← heq, calcMovedSolute_eq_self s.tip.solute s.tip.vol htvpos]
      omega
  | transfer srcId dstId v =>
    simp only [applyDeckStep]
    cases findWell srcId s.wells with
    | none => exact htwf
    | some _ =>
      cases findWell dstId s.wells with
      | none => exact htwf
      | some _ => intro _; rfl

/-- Single-step exact solute conservation across deck wells and pipette barrel. -/
theorem step_conserves_total_solute (s : DeckState) (st : RehearsalStep)
    (htwf : TipWellFormed s.tip)
    (hz : AllWellsZeroEmptySolute s.wells) (hok : checkDeckStep s st = none) :
    totalWellsSolute (applyDeckStep s st).wells + (applyDeckStep s st).tip.solute =
      totalWellsSolute s.wells + s.tip.solute := by
  cases st with
  | pickTip =>
    simp only [checkDeckStep] at hok
    by_cases ht : s.tip == .noTip
    · have heq : s.tip = .noTip := eq_of_beq ht
      simp [applyDeckStep, heq, TipStatus.solute]
    · simp [ht] at hok
  | dropTip =>
    simp only [checkDeckStep, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
    rcases hok with ⟨_, hvol0⟩
    have hsol0 : s.tip.solute = 0 := htwf hvol0
    simp only [applyDeckStep]
    rw [hsol0]
    rfl
  | aspirate srcId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      simp only [hsrc, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, _, _, _, _, _, hen⟩
      simp only [applyDeckStep, hsrc, stepTipAfterAspirate_solute]
      have h1 := totalWellsSolute_update srcId (takeFromWell v) src s.wells hsrc
      have hsrc_z : src.vol = 0 → src.soluteAmt = 0 := hz src (findWell_mem hsrc)
      have hsol := takeFromWell_solute v src (by omega) hsrc_z
      omega
  | dispense dstId v air =>
    simp only [checkDeckStep] at hok
    cases hdst : findWell dstId s.wells with
    | none => simp [hdst] at hok
    | some dst =>
      simp only [hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, htip, hvle, _, _, _, _⟩
      have hne : s.tip ≠ .noTip := by
        intro hc; rw [hc] at htip; simp at htip
      simp only [applyDeckStep, hdst, stepTipAfterDispense_solute _ _ _ _ _ hne]
      have h1 := totalWellsSolute_update dstId
        (addBarrelToWell v (calcMovedSolute s.tip.solute v s.tip.vol)
          (v > calcMovedSolute s.tip.solute v s.tip.vol || ((tipTouchFlags s.tip).1 && !(tipTouchFlags s.tip).2))
          (calcMovedSolute s.tip.solute v s.tip.vol > 0)
          (tipTouchFlags s.tip).1 (tipTouchFlags s.tip).2 air) dst s.wells hdst
      simp only [addBarrelToWell] at h1
      have hle := calcMovedSolute_le s.tip.solute v s.tip.vol hvle
      omega
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, htv0, _, _, _, _, _, _, hen, _⟩
        have hts0 : s.tip.solute = 0 := htwf htv0
        simp only [applyDeckStep, hsrc, hdst, stepTipAfterTransfer_solute, hts0]
        have h1 := totalWellsSolute_update srcId (takeFromWell v) src s.wells hsrc
        have hdst2 : findWell dstId (updateWell srcId (takeFromWell v) s.wells) = some dst := by
          rw [findWell_update_ne srcId dstId (takeFromWell v) (takeFromWell_wellId v) hne]
          exact hdst
        have h2 := totalWellsSolute_update dstId (addToWell src v (tipTouchFlags s.tip).1 (tipTouchFlags s.tip).2)
                    dst (updateWell srcId (takeFromWell v) s.wells) hdst2
        have hsrc_z : src.vol = 0 → src.soluteAmt = 0 := hz src (findWell_mem hsrc)
        have hsol := takeFromWell_solute v src (by omega) hsrc_z
        simp only [addToWell] at h2
        omega
  | mix wid _ _ =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      simp only [applyDeckStep, hfw, stepTipAfterMix_solute]
      have hup := totalWellsSolute_update wid
        (fun x => { x with hasBuffer := x.hasBuffer || (tipTouchFlags s.tip).1,
                           hasSample := x.hasSample || (tipTouchFlags s.tip).2 }) w s.wells hfw
      simp at hup
      omega
  | incubate _ _ _ => rfl
  | sealWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsSolute_update wid (fun x => { x with sealed := true }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega
  | thawWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsSolute_update wid (fun x => { x with frozen := false }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega

theorem runRehearsalSteps_conserves_solute (s sEnd : DeckState) (steps : List RehearsalStep)
    (hpmin : 0 < s.pipMin) (htwf : TipWellFormed s.tip)
    (hz : AllWellsZeroEmptySolute s.wells)
    (hrun : runRehearsalSteps s steps = .ok sEnd) :
    totalWellsSolute sEnd.wells + sEnd.tip.solute = totalWellsSolute s.wells + s.tip.solute := by
  induction steps generalizing s with
  | nil =>
    simp [runRehearsalSteps] at hrun
    subst hrun
    rfl
  | cons st rest ih =>
    simp only [runRehearsalSteps] at hrun
    cases hck : checkDeckStep s st with
    | some v => simp [hck] at hrun
    | none =>
      simp only [hck] at hrun
      have hp' : 0 < (applyDeckStep s st).pipMin := by rw [step_preserves_pipMin]; exact hpmin
      have htwf' := step_preserves_tip_well_formed s st hck hpmin htwf
      have hz' := step_preserves_zero_empty_solute s st hck hpmin hz
      rw [ih (applyDeckStep s st) hp' htwf' hz' hrun,
          step_conserves_total_solute s st htwf hz hck]

theorem step_preserves_capacity (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) (hfit : AllWellsFit s.wells) :
    AllWellsFit (applyDeckStep s st).wells := by
  cases st with
  | pickTip => exact hfit
  | dropTip => exact hfit
  | incubate wid tempC durSec => exact hfit
  | sealWell wid =>
    intro x hx
    rcases mem_updateWell wid _ x s.wells hx with hx0 | ⟨w0, hfw, rfl⟩
    · exact hfit x hx0
    · exact hfit w0 (findWell_mem hfw)
  | thawWell wid =>
    intro x hx
    rcases mem_updateWell wid _ x s.wells hx with hx0 | ⟨w0, hfw, rfl⟩
    · exact hfit x hx0
    · exact hfit w0 (findWell_mem hfw)
  | mix wid v reps =>
    simp only [applyDeckStep]
    cases hfw : findWell wid s.wells with
    | none => exact hfit
    | some w =>
      intro x hx
      rcases mem_updateWell wid _ x s.wells hx with hx0 | ⟨w0, hfw0, rfl⟩
      · exact hfit x hx0
      · exact hfit w0 (findWell_mem hfw0)
  | aspirate srcId v =>
    simp only [applyDeckStep]
    cases hsrc : findWell srcId s.wells with
    | none => exact hfit
    | some src =>
      intro x hx
      rcases mem_updateWell srcId (takeFromWell v) x s.wells hx with hx0 | ⟨w0, hfw0, rfl⟩
      · exact hfit x hx0
      · have hsfit := hfit w0 (findWell_mem hfw0)
        rw [takeFromWell_vol, takeFromWell_cap]
        omega
  | dispense dstId v air =>
    simp only [checkDeckStep] at hok
    cases hdst : findWell dstId s.wells with
    | none => simp [hdst] at hok
    | some dst =>
      simp only [hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, _, _, _, _, _, hcap⟩
      simp only [applyDeckStep, hdst]
      intro x hx
      rcases mem_updateWell dstId _ x s.wells hx with hx0 | ⟨w0, hfw0, rfl⟩
      · exact hfit x hx0
      · rw [hdst] at hfw0; cases hfw0
        simpa [addBarrelToWell] using hcap
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, _, _, _, _, _, _, _, _, hcap⟩
        simp only [applyDeckStep, hsrc, hdst]
        intro x hx
        have hdst2 : findWell dstId (updateWell srcId (takeFromWell v) s.wells) = some dst := by
          rw [findWell_update_ne srcId dstId (takeFromWell v) (takeFromWell_wellId v) hne]
          exact hdst
        rcases mem_updateWell dstId (addToWell src v (tipTouchFlags s.tip).1 (tipTouchFlags s.tip).2) x _ hx with hx1 | ⟨w0, hfw0, rfl⟩
        · rcases mem_updateWell srcId (takeFromWell v) x s.wells hx1 with hx0 | ⟨w1, hfw1, rfl⟩
          · exact hfit x hx0
          · rw [hsrc] at hfw1; cases hfw1
            have hsfit := hfit src (findWell_mem hsrc)
            rw [takeFromWell_vol, takeFromWell_cap]
            omega
        · rw [hdst2] at hfw0; cases hfw0
          simpa [addToWell] using hcap

theorem runRehearsalSteps_preserves_capacity (s sEnd : DeckState) (steps : List RehearsalStep)
    (hfit : AllWellsFit s.wells) (hr : runRehearsalSteps s steps = .ok sEnd) :
    AllWellsFit sEnd.wells := by
  induction steps generalizing s with
  | nil =>
    simp [runRehearsalSteps] at hr
    subst hr
    exact hfit
  | cons st rest ih =>
    simp only [runRehearsalSteps] at hr
    cases hck : checkDeckStep s st with
    | some v => simp [hck] at hr
    | none =>
      simp only [hck] at hr
      exact ih (applyDeckStep s st) (step_preserves_capacity s st hck hfit) hr

/-- Universal capacity, conservation, and tip-cleanup theorem for accepted rehearsals. -/
theorem checkRehearsal_preserves_capacity (s sEnd : DeckState) (protoHash : Nat)
    (steps : List RehearsalStep)
    (hok : checkRehearsal s protoHash steps = .ok sEnd) :
    AllWellsFit sEnd.wells ∧ totalWellsVol sEnd.wells = totalWellsVol s.wells ∧ sEnd.tip = .noTip := by
  unfold checkRehearsal at hok
  cases hi : initDeckOK s protoHash with
  | some v => simp [hi] at hok
  | none =>
    simp only [hi] at hok
    unfold initDeckOK at hi
    simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true, decide_eq_true_eq] at hi
    rcases hi with ⟨_, htip0, _, hinitAll, _⟩
    have hfit0 : AllWellsFit s.wells := fun w hw => (hinitAll w hw).1
    have htipEq0 : s.tip = .noTip := eq_of_beq htip0
    cases hr : runRehearsalSteps s steps with
    | error v => simp [hr] at hok
    | ok sMid =>
      simp only [hr] at hok
      by_cases htip : sMid.tip == .noTip
      · simp [htip] at hok
        subst hok
        have hendEq : sMid.tip = .noTip := eq_of_beq htip
        exact ⟨runRehearsalSteps_preserves_capacity s sMid steps hfit0 hr,
               runRehearsalSteps_conserves s sMid steps htipEq0 hendEq hr,
               hendEq⟩
      · simp [htip] at hok

/-- Universal solute conservation and non-increase theorem for accepted rehearsals. -/
theorem checkRehearsal_conserves_and_bounds_solute (s sEnd : DeckState) (protoHash : Nat)
    (steps : List RehearsalStep)
    (hok : checkRehearsal s protoHash steps = .ok sEnd) :
    totalWellsSolute sEnd.wells = totalWellsSolute s.wells ∧
    totalWellsSolute sEnd.wells ≤ totalWellsSolute s.wells := by
  unfold checkRehearsal at hok
  cases hi : initDeckOK s protoHash with
  | some v => simp [hi] at hok
  | none =>
    simp only [hi] at hok
    unfold initDeckOK at hi
    simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true, decide_eq_true_eq] at hi
    rcases hi with ⟨_, htip0, _, hinitAll, ⟨hpmin, _⟩⟩
    have hz0 : AllWellsZeroEmptySolute s.wells := fun w hw => (hinitAll w hw).2.2
    have htipEq0 : s.tip = .noTip := eq_of_beq htip0
    have htwf0 : TipWellFormed s.tip := by rw [htipEq0]; intro _; rfl
    cases hr : runRehearsalSteps s steps with
    | error v => simp [hr] at hok
    | ok sMid =>
      simp only [hr] at hok
      by_cases htip : sMid.tip == .noTip
      · simp [htip] at hok
        subst hok
        have hendEq : sMid.tip = .noTip := eq_of_beq htip
        have hsol := runRehearsalSteps_conserves_solute s sMid steps hpmin htwf0 hz0 hr
        simp [htipEq0, hendEq, TipStatus.solute] at hsol
        exact ⟨hsol, Nat.le_of_eq hsol⟩
      · simp [htip] at hok

/-- Bidirectional concentration theorem (high -> low): concentrated tip jumping into pre-diluted well is blocked. -/
theorem concentrated_tip_blocked_on_diluted_well
    (pv ps lVol lSol : Nat) (snaps : List ConcSnapshot) (tBuf tSamp : Bool) (w : WellState)
    (hlpos : 0 < lVol ∧ 0 < lSol ∧ 0 < w.vol)
    (hjump : w.soluteAmt * lVol * (1000 + concTolPermille) < lSol * w.vol * 1000) :
    tipMayEnterWell (.usedTip pv ps lVol lSol snaps tBuf tSamp) w = false := by
  rcases hlpos with ⟨hlv, hls, _⟩
  have hlast : lastConcAllowsWell lVol lSol w = false := by
    unfold lastConcAllowsWell
    rw [decide_eq_false_iff_not]
    rintro (h1 | h2 | ⟨_, hle⟩)
    · omega
    · omega
    · exact Nat.not_le_of_gt hjump hle
  simp [tipMayEnterWell, hlast]

/-- Bidirectional concentration theorem (low -> high): diluted tip re-entering higher-concentration well is blocked. -/
theorem diluted_tip_blocked_on_concentrated_well
    (pv ps lVol lSol : Nat) (sn : ConcSnapshot) (snaps : List ConcSnapshot)
    (tBuf tSamp : Bool) (w : WellState)
    (hmem : sn ∈ snaps)
    (hspos : 0 < sn.vol ∧ 0 < sn.solute ∧ 0 < w.vol)
    (hrev : sn.solute * w.vol * (1000 + concTolPermille) < w.soluteAmt * sn.vol * 1000) :
    tipMayEnterWell (.usedTip pv ps lVol lSol snaps tBuf tSamp) w = false := by
  rcases hspos with ⟨hsv, hss, hwv⟩
  have hsn : snapshotAllowsWell sn w = false := by
    unfold snapshotAllowsWell
    rw [decide_eq_false_iff_not]
    rintro (h1 | h2 | h3 | hle)
    · omega
    · omega
    · omega
    · exact Nat.not_le_of_gt hrev hle
  have hall : snaps.all (fun x => snapshotAllowsWell x w) = false := by
    rw [List.all_eq_false]
    exact ⟨sn, hmem, by simp [hsn]⟩
  simp [tipMayEnterWell, hall]

/-- Episodic recall fast-deny theorem: any protocol hash present in `failedHashes` is rejected. -/
theorem failed_hash_always_blocked (s : DeckState) (protoHash : Nat) (steps : List RehearsalStep)
    (hseen : protoHash ∈ s.failedHashes) :
    ∀ sEnd, checkRehearsal s protoHash steps ≠ .ok sEnd := by
  intro sEnd hok
  unfold checkRehearsal initDeckOK at hok
  simp [firstViolation, hseen] at hok

/-! ## 2. Idea #10: Rusty-SOP Freshness & Deck-Epoch Rehearsal Gate -/

structure SopFreshnessSpec where
  daysSinceLastRun     : Nat
  maxStaleDays         : Nat
  validatedDeckEpoch   : Nat
  liveDeckEpoch        : Nat
  bottomTraceRefreshed : Bool
  microRehearsalPassed : Bool
  deriving DecidableEq, Repr

def sopIsRusty (p : SopFreshnessSpec) : Bool :=
  decide (p.maxStaleDays < p.daysSinceLastRun ∨ p.validatedDeckEpoch ≠ p.liveDeckEpoch)

def checkRustySopGate (p : SopFreshnessSpec) : Option RegimeViolation :=
  if sopIsRusty p then
    firstViolation
      [ (p.microRehearsalPassed && p.bottomTraceRefreshed,
          { rule := "rusty_sop_requires_micro_rehearsal",
            detail := "stale or epoch-shifted SOP requires micro-rehearsal and Bottom Reasoning Trace refresh" }) ]
  else
    none

theorem stale_or_epoch_shifted_sop_blocked (p : SopFreshnessSpec)
    (hrusty : p.maxStaleDays < p.daysSinceLastRun ∨ p.validatedDeckEpoch ≠ p.liveDeckEpoch)
    (hunrefreshed : p.microRehearsalPassed = false ∨ p.bottomTraceRefreshed = false) :
    checkRustySopGate p ≠ none := by
  intro hok
  have hr : sopIsRusty p = true := decide_eq_true hrusty
  unfold checkRustySopGate at hok
  simp only [hr, ↓reduceIte, firstViolation_cons, firstViolation_nil, and_true, Bool.and_eq_true] at hok
  rcases hunrefreshed with hm | hb
  · rw [hm] at hok; simp at hok
  · rw [hb] at hok; simp at hok

/-! ## 3. Idea #11: 4-Way Causal Attribution, Retry Routing & Negative-Result Ledger -/

structure AssayTelemetry where
  preGateCertified          : Bool
  acousticNormal            : Bool
  scheduleWindowsRespected  : Bool
  tactileSeatedCleanly      : Bool
  posControlPassed          : Bool
  negControlBlankClean      : Bool
  spectralResidualPermille  : Nat
  maxResidualPermille       : Nat
  precursorOverlapPermille  : Nat
  maxOverlapPermille        : Nat
  signalAboveActivityThresh : Bool
  deriving DecidableEq, Repr

inductive AttributionOutcome where
  | executionArtifact
  | ambiguousCharacterization
  | certifiedPositive
  | certifiedNegative
  deriving DecidableEq, Repr

def executionClean (t : AssayTelemetry) : Bool :=
  t.preGateCertified &&
  t.acousticNormal &&
  t.scheduleWindowsRespected &&
  t.tactileSeatedCleanly &&
  t.posControlPassed &&
  t.negControlBlankClean

def characterizationIdentifiable (t : AssayTelemetry) : Bool :=
  decide (t.spectralResidualPermille ≤ t.maxResidualPermille ∧
          t.precursorOverlapPermille ≤ t.maxOverlapPermille)

def attributeAssayOutcome (t : AssayTelemetry) : AttributionOutcome :=
  if !executionClean t then
    .executionArtifact
  else if !characterizationIdentifiable t then
    .ambiguousCharacterization
  else if t.signalAboveActivityThresh then
    .certifiedPositive
  else
    .certifiedNegative

def admitToScientificMemory (o : AttributionOutcome) : Bool :=
  match o with
  | .certifiedPositive => true
  | .certifiedNegative => true
  | _                  => false

/-- Reconciled fast-deny policy distinguishing deterministic safety failures from bounded robot retries. -/
def shouldFastDenyRetry
    (hasDeterministicVerifyFailure : Bool)
    (latestOutcome : Option AttributionOutcome)
    (consecArtifacts maxRetries : Nat) : Bool :=
  if hasDeterministicVerifyFailure then
    true
  else
    match latestOutcome with
    | some .executionArtifact => decide (maxRetries < consecArtifacts)
    | some .ambiguousCharacterization => true
    | some .certifiedPositive => false
    | some .certifiedNegative => false
    | none => false

theorem deterministic_failure_always_fast_denied
    (o : Option AttributionOutcome) (c m : Nat) :
    shouldFastDenyRetry true o c m = true := rfl

theorem bounded_execution_artifact_permitted_to_retry
    (c m : Nat) (hb : c ≤ m) :
    shouldFastDenyRetry false (some .executionArtifact) c m = false := by
  simp [shouldFastDenyRetry]
  omega

theorem corrupted_run_never_poisons_memory (t : AssayTelemetry)
    (hfault : t.preGateCertified = false ∨ t.acousticNormal = false ∨
              t.scheduleWindowsRespected = false ∨ t.tactileSeatedCleanly = false ∨
              t.posControlPassed = false ∨ t.negControlBlankClean = false) :
    attributeAssayOutcome t = .executionArtifact ∧
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  have hex : executionClean t = false := by
    unfold executionClean
    rcases hfault with h | h | h | h | h | h <;> simp [h]
  unfold attributeAssayOutcome
  simp [hex, admitToScientificMemory]

theorem certified_negative_sound (t : AssayTelemetry)
    (hneg : attributeAssayOutcome t = .certifiedNegative) :
    executionClean t = true ∧
    t.spectralResidualPermille ≤ t.maxResidualPermille ∧
    t.precursorOverlapPermille ≤ t.maxOverlapPermille ∧
    t.signalAboveActivityThresh = false := by
  unfold attributeAssayOutcome at hneg
  cases hex : executionClean t with
  | false => simp [hex] at hneg
  | true =>
    simp only [hex] at hneg
    cases hid : characterizationIdentifiable t with
    | false => simp [hid] at hneg
    | true =>
      simp only [hid] at hneg
      cases hsig : t.signalAboveActivityThresh with
      | true => simp [hsig] at hneg
      | false =>
        unfold characterizationIdentifiable at hid
        have ⟨hr, ho⟩ := of_decide_eq_true hid
        exact ⟨rfl, hr, ho, rfl⟩

/-! ## 4. Wegscheider–Hess Thermodynamic Cycle Closure, Detailed Balance, Gibbs Phase Rule & Barrier Pruning -/

/-- Discrete chemical species identifier for reaction network formalization. -/
abbrev Species := Nat

/-- State-function standard chemical potential `μ : Species → Int` in exact integer J/mol. -/
abbrev ChemPotential := Species → Int

/-- Directed reaction free-energy table `ΔG(u → v)` in integer J/mol (conservative or ML-predicted). -/
abbrev ReactionEnergyTable := Species → Species → Int

/-- Exact state-function reaction free energy `ΔG(u → v) = μ(v) - μ(u)`. -/
def reactionDeltaG (mu : ChemPotential) (u v : Species) : Int :=
  mu v - mu u

/-- Final vertex visited along a sequential reaction walk starting at `u`. -/
def pathLast (u : Species) : List Species → Species
  | [] => u
  | v :: vs => pathLast v vs

/-- Cumulative reaction free energy `∑ ΔG` along a sequential walk starting at `u`. -/
def pathDeltaGSum (dg : ReactionEnergyTable) : Species → List Species → Int
  | _, [] => 0
  | u, v :: vs => dg u v + pathDeltaGSum dg v vs

/-- Closed-loop free-energy curl `∮ ΔG` around `v₀ → intermediates → v₀`. -/
def cycleCurl (dg : ReactionEnergyTable) (v0 : Species) (intermediates : List Species) : Int :=
  pathDeltaGSum dg v0 (intermediates ++ [v0])

/-- Decidable Wegscheider–Hess cycle-closure gate (`∮ ΔG = 0`). -/
def checkCycleClosure (dg : ReactionEnergyTable) (v0 : Species) (intermediates : List Species) : Bool :=
  decide (cycleCurl dg v0 intermediates = 0)

theorem pathLast_append_singleton (u last : Species) (walk : List Species) :
    pathLast u (walk ++ [last]) = last := by
  induction walk generalizing u with
  | nil => rfl
  | cons v vs ih => exact ih v

/-- State-function chemical potentials telescope cleanly along any multi-step reaction walk. -/
theorem hess_path_telescopes (mu : ChemPotential) (u : Species) (walk : List Species) :
    pathDeltaGSum (reactionDeltaG mu) u walk = mu (pathLast u walk) - mu u := by
  induction walk generalizing u with
  | nil =>
    simp [pathDeltaGSum, pathLast]
  | cons v vs ih =>
    simp only [pathDeltaGSum, pathLast, reactionDeltaG]
    rw [ih v]
    omega

/-- Wegscheider–Hess Thermodynamic Cycle Closure: around any closed reaction loop
    `v₀ → v₁ → ... → vₖ = v₀`, `∑ ΔG = 0`, proving no perpetual-motion free-energy gain is possible. -/
theorem hess_cycle_zero_sum (mu : ChemPotential) (v0 : Species) (walk : List Species)
    (hclosed : pathLast v0 walk = v0) :
    pathDeltaGSum (reactionDeltaG mu) v0 walk = 0 := by
  rw [hess_path_telescopes, hclosed]
  omega

/-- Closed-loop curl `∮ ΔG` around `v₀ → intermediates → v₀` vanishes identically for any state potential `μ`. -/
theorem hess_closed_loop_curl_zero (mu : ChemPotential) (v0 : Species) (intermediates : List Species) :
    cycleCurl (reactionDeltaG mu) v0 intermediates = 0 := by
  unfold cycleCurl
  apply hess_cycle_zero_sum
  exact pathLast_append_singleton v0 v0 intermediates

theorem pathDeltaGSum_congr (dg1 dg2 : ReactionEnergyTable)
    (heq : ∀ u v : Species, dg1 u v = dg2 u v)
    (u : Species) (walk : List Species) :
    pathDeltaGSum dg1 u walk = pathDeltaGSum dg2 u walk := by
  induction walk generalizing u with
  | nil => rfl
  | cons w ws ih =>
    simp only [pathDeltaGSum, heq u w, ih w]

/-- Any ML-predicted `ΔG` table with `∮ ΔG ≠ 0` is provably rejected by `checkCycleClosure`
    and cannot be realized by any state-function chemical potential `μ : Species → Int`. -/
theorem nonzero_cycle_curl_violates_thermodynamics
    (dg : ReactionEnergyTable) (v0 : Species) (intermediates : List Species)
    (hcurl : cycleCurl dg v0 intermediates ≠ 0) :
    checkCycleClosure dg v0 intermediates = false ∧
    ¬ (∃ mu : ChemPotential, ∀ u v : Species, dg u v = reactionDeltaG mu u v) := by
  constructor
  · unfold checkCycleClosure
    simp [hcurl]
  · rintro ⟨mu, hmu⟩
    have heq : cycleCurl dg v0 intermediates = cycleCurl (reactionDeltaG mu) v0 intermediates := by
      unfold cycleCurl
      exact pathDeltaGSum_congr dg (reactionDeltaG mu) hmu v0 (intermediates ++ [v0])
    rw [hess_closed_loop_curl_zero] at heq
    exact hcurl heq

/-- Wegscheider Microscopic Reversibility (Detailed Balance): if forward and reverse activation
    barriers satisfy `ΔG‡(u→v) - ΔG‡(v→u) = μ(v) - μ(u)`, the net barrier asymmetry around any
    closed cycle vanishes identically. -/
theorem wegscheider_detailed_balance_cycle_zero
    (fwdBarrier : Species → Species → Int) (mu : ChemPotential)
    (hdb : ∀ u v : Species, fwdBarrier u v - fwdBarrier v u = reactionDeltaG mu u v)
    (v0 : Species) (intermediates : List Species) :
    cycleCurl (fun u v => fwdBarrier u v - fwdBarrier v u) v0 intermediates = 0 := by
  have heq :
      cycleCurl (fun u v => fwdBarrier u v - fwdBarrier v u) v0 intermediates =
      cycleCurl (reactionDeltaG mu) v0 intermediates := by
    unfold cycleCurl
    exact pathDeltaGSum_congr (fun u v => fwdBarrier u v - fwdBarrier v u) (reactionDeltaG mu) hdb v0 (intermediates ++ [v0])
  rw [heq]
  exact hess_closed_loop_curl_zero mu v0 intermediates

/-- Intensive environmental degrees of freedom in the Gibbs phase rule:
    `2` when `(T, P)` both vary (`nonIsobaric = true`), `1` when isobaric (`nonIsobaric = false`). -/
def gibbsEnvOffset (nonIsobaric : Bool) : Int :=
  if nonIsobaric then 2 else 1

/-- Gibbs degrees of freedom `F = C - P + (2 or 1)`. -/
def gibbsDegreesOfFreedom (components phases : Nat) (nonIsobaric : Bool) : Int :=
  (components : Int) - (phases : Int) + gibbsEnvOffset nonIsobaric

/-- Decidable Gibbs phase rule gate (`components ≥ 1`, `phases ≥ 1`, and `F = C - P + (2 or 1) ≥ 0`). -/
def checkGibbsPhaseRule (components phases : Nat) (nonIsobaric : Bool) : Bool :=
  decide (1 ≤ components ∧ 1 ≤ phases ∧ 0 ≤ gibbsDegreesOfFreedom components phases nonIsobaric)

theorem checkGibbsPhaseRule_true_iff (components phases : Nat) (nonIsobaric : Bool) :
    checkGibbsPhaseRule components phases nonIsobaric = true ↔
      1 ≤ components ∧ 1 ≤ phases ∧ 0 ≤ gibbsDegreesOfFreedom components phases nonIsobaric := by
  unfold checkGibbsPhaseRule
  simp

theorem gibbs_negative_dof_denied (components phases : Nat) (nonIsobaric : Bool)
    (hneg : gibbsDegreesOfFreedom components phases nonIsobaric < 0) :
    checkGibbsPhaseRule components phases nonIsobaric = false := by
  unfold checkGibbsPhaseRule
  simp
  omega

/-- Overconstrained phase coexistence (`P > C + 2` non-isobaric, or `P > C + 1` isobaric) yields
    `F < 0` and is unconditionally denied by `checkGibbsPhaseRule`. -/
theorem overconstrained_phase_coexistence_denied
    (components phases : Nat) (nonIsobaric : Bool)
    (hover : phases > components + (if nonIsobaric then 2 else 1)) :
    gibbsDegreesOfFreedom components phases nonIsobaric < 0 ∧
    checkGibbsPhaseRule components phases nonIsobaric = false := by
  have hdof : gibbsDegreesOfFreedom components phases nonIsobaric < 0 := by
    unfold gibbsDegreesOfFreedom gibbsEnvOffset
    cases nonIsobaric <;> simp at hover ⊢ <;> omega
  exact ⟨hdof, gibbs_negative_dof_denied components phases nonIsobaric hdof⟩

/-- Elementary reaction step energetics in exact integer J/mol. -/
structure ElementaryStepThermo where
  src          : Species
  dst          : Species
  deltaG       : Int
  deltaGDagger : Int
  deriving DecidableEq, Repr

/-- Cumulative reaction free energy `ΔG_rxn = ∑ ΔG_i` across a reaction pathway. -/
def cumulativeDeltaG : List ElementaryStepThermo → Int
  | [] => 0
  | s :: rest => s.deltaG + cumulativeDeltaG rest

/-- Maximum elementary activation barrier `max_i ΔG‡_i` along a pathway (bounded below by `0`). -/
def maxStepBarrier : List ElementaryStepThermo → Int
  | [] => 0
  | s :: rest => max s.deltaGDagger (maxStepBarrier rest)

/-- Decidable thermodynamic & Eyring-barrier pruning gate (`checkPathwayFeasible`):
    a non-empty pathway can reach target conversion `η_min` within `t_max` at temperature `T`
    only if `ΔG_rxn ≤ deltaGMax` (equilibrium ceiling) and `max_i ΔG‡_i ≤ eyringCeiling`
    (Eyring transition-state ceiling `E_ceiling(T, t_max)`). -/
def checkPathwayFeasible
    (steps : List ElementaryStepThermo)
    (deltaGMax eyringCeiling : Int) : Bool :=
  decide (steps ≠ [] ∧ cumulativeDeltaG steps ≤ deltaGMax ∧ maxStepBarrier steps ≤ eyringCeiling)

/-- Monotone conversion-viability predicate linking free-energy ceilings to attainable conversion
    `η(t_max)` (in integer permille `0..1000`): a pathway reaches `etaMinPermille` within `t_max`
    only when both equilibrium driving force (`ΔG_rxn ≤ deltaGMax`) and Eyring kinetic flux
    (`maxStepBarrier ≤ eyringCeiling`) are satisfied on a non-empty step sequence. -/
def CanReachTargetConversion
    (steps : List ElementaryStepThermo)
    (deltaGMax eyringCeiling : Int)
    (etaAttainedPermille etaMinPermille : Nat) : Prop :=
  steps ≠ [] ∧
  etaMinPermille ≤ etaAttainedPermille ∧
  cumulativeDeltaG steps ≤ deltaGMax ∧
  maxStepBarrier steps ≤ eyringCeiling

theorem cumulativeDeltaG_append (xs ys : List ElementaryStepThermo) :
    cumulativeDeltaG (xs ++ ys) = cumulativeDeltaG xs + cumulativeDeltaG ys := by
  induction xs with
  | nil => simp [cumulativeDeltaG]
  | cons x rest ih =>
    simp only [List.cons_append, cumulativeDeltaG, ih]
    omega

theorem maxStepBarrier_nonneg (steps : List ElementaryStepThermo) :
    0 ≤ maxStepBarrier steps := by
  induction steps with
  | nil => simp [maxStepBarrier]
  | cons s rest ih =>
    simp only [maxStepBarrier]
    omega

theorem mem_le_maxStepBarrier {s : ElementaryStepThermo} {steps : List ElementaryStepThermo}
    (hmem : s ∈ steps) :
    s.deltaGDagger ≤ maxStepBarrier steps := by
  induction steps with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.mem_cons] at hmem
    simp only [maxStepBarrier]
    rcases hmem with rfl | htl
    · omega
    · have hsub := ih htl
      omega

theorem maxStepBarrier_append_ge_left (pfx sfx : List ElementaryStepThermo) :
    maxStepBarrier pfx ≤ maxStepBarrier (pfx ++ sfx) := by
  induction pfx with
  | nil =>
    simp only [List.nil_append, maxStepBarrier]
    exact maxStepBarrier_nonneg sfx
  | cons hd tl ih =>
    simp only [List.cons_append, maxStepBarrier]
    omega

/-- Endergonic pruning soundness: if cumulative `ΔG_rxn > ΔG_max(T)`, `checkPathwayFeasible`
    returns `false` and the pathway cannot reach target conversion `η_min`. -/
theorem pathway_endergonic_exceeds_max_denied
    (steps : List ElementaryStepThermo) (deltaGMax eyringCeiling : Int)
    (etaAttained etaMin : Nat)
    (hend : cumulativeDeltaG steps > deltaGMax) :
    checkPathwayFeasible steps deltaGMax eyringCeiling = false ∧
    ¬ CanReachTargetConversion steps deltaGMax eyringCeiling etaAttained etaMin := by
  constructor
  · unfold checkPathwayFeasible
    simp
    omega
  · unfold CanReachTargetConversion
    rintro ⟨_, _, hle, _⟩
    omega

/-- Eyring ceiling pruning soundness: if any elementary step has activation barrier
    `ΔG‡ > E_ceiling(T, t_max)`, `checkPathwayFeasible` returns `false` and the pathway
    cannot reach target conversion `η_min` within `t_max`. -/
theorem pathway_barrier_exceeds_ceiling_denied
    (steps : List ElementaryStepThermo) (s : ElementaryStepThermo)
    (deltaGMax eyringCeiling : Int) (etaAttained etaMin : Nat)
    (hmem : s ∈ steps) (hbar : s.deltaGDagger > eyringCeiling) :
    checkPathwayFeasible steps deltaGMax eyringCeiling = false ∧
    ¬ CanReachTargetConversion steps deltaGMax eyringCeiling etaAttained etaMin := by
  have hmax : maxStepBarrier steps > eyringCeiling := by
    have hle := mem_le_maxStepBarrier hmem
    omega
  constructor
  · unfold checkPathwayFeasible
    simp
    omega
  · unfold CanReachTargetConversion
    rintro ⟨_, _, _, hle⟩
    omega

/-- Branch-and-bound prefix pruning soundness: once a partial pathway prefix `pfx` has
    `maxStepBarrier pfx > eyringCeiling`, EVERY continuation `pfx ++ sfx` is guaranteed
    infeasible (`checkPathwayFeasible = false`), certifying zero false negatives when pruning! -/
theorem prefix_barrier_pruning_sound
    (pfx sfx : List ElementaryStepThermo) (deltaGMax eyringCeiling : Int)
    (hpfx : maxStepBarrier pfx > eyringCeiling) :
    checkPathwayFeasible (pfx ++ sfx) deltaGMax eyringCeiling = false := by
  have hge := maxStepBarrier_append_ge_left pfx sfx
  unfold checkPathwayFeasible
  simp
  omega

/-! ## Compile-Time `#guard` Verification Witnesses -/

private def sampleDeck : DeckState :=
  { wells := [ { wellId := 1, vol := 1000, cap := 2000, deadVol := 100, soluteAmt := 500,
                 hasBuffer := true, hasSample := true, frozen := true, sealed := false },
               { wellId := 2, vol := 500, cap := 2000, deadVol := 100, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false } ],
    tip := .noTip,
    pipMin := 10,
    pipMax := 1000,
    failedHashes := [999] }

#guard (checkRehearsal sampleDeck 42
         [.thawWell 1, .pickTip, .transfer 1 2 200, .dropTip, .sealWell 2, .incubate 2 90 60]).isOk == true

#guard (checkRehearsal sampleDeck 999 [.pickTip, .dropTip]).isOk == false

#guard (checkRehearsal sampleDeck 42
         [.thawWell 1, .pickTip, .transfer 1 2 200, .dropTip, .incubate 2 90 60]).isOk == false

-- Multi-dispense witness: aspirate 200.0 uL -> air-dispense 100.0 uL into two wells cleanly
private def multiDispDeck : DeckState :=
  { wells := [ { wellId := 1, vol := 10000, cap := 150000, deadVol := 5000, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false,
                 isReagentStock := true },
               { wellId := 2, vol := 500, cap := 3000, deadVol := 50, soluteAmt := 500,
                 hasBuffer := false, hasSample := true, frozen := false, sealed := false },
               { wellId := 3, vol := 500, cap := 3000, deadVol := 50, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false } ],
    tip := .noTip,
    pipMin := 200,
    pipMax := 3000,
    failedHashes := [] }

#guard (checkRehearsal multiDispDeck 7
         [.pickTip, .aspirate 1 2000, .dispense 2 1000 true, .dispense 3 1000 true, .dropTip]).isOk == true

-- Submerged multi-dispense without airDispense carries sample residue from well 2 into well 3 -> blocked!
#guard (checkRehearsal multiDispDeck 7
         [.pickTip, .aspirate 1 2000, .dispense 2 1000 false, .dispense 3 1000 false, .dropTip]).isOk == false

-- Jump-down concentration check: mixing high-conc well 1 (1:2) then low-conc well 2 (1:10) without transfer -> blocked!
private def jumpConcDeck : DeckState :=
  { wells := [ { wellId := 1, vol := 1000, cap := 3000, deadVol := 50, soluteAmt := 500,
                 hasBuffer := true, hasSample := true, frozen := false, sealed := false },
               { wellId := 2, vol := 1000, cap := 3000, deadVol := 50, soluteAmt := 100,
                 hasBuffer := true, hasSample := true, frozen := false, sealed := false } ],
    tip := .noTip,
    pipMin := 200,
    pipMax := 3000,
    failedHashes := [] }

#guard (checkRehearsal jumpConcDeck 8
         [.pickTip, .mix 1 500 2, .mix 2 500 2, .dropTip]).isOk == false

-- Reverse-dilution check: mixing low-conc well 2 (1:10) then high-conc well 1 (1:2) -> blocked!
#guard (checkRehearsal jumpConcDeck 9
         [.pickTip, .mix 2 500 2, .mix 1 500 2, .dropTip]).isOk == false

#guard (checkRustySopGate
         { daysSinceLastRun := 30, maxStaleDays := 14, validatedDeckEpoch := 3,
           liveDeckEpoch := 3, bottomTraceRefreshed := false, microRehearsalPassed := false }).isSome == true

#guard (checkRustySopGate
         { daysSinceLastRun := 30, maxStaleDays := 14, validatedDeckEpoch := 3,
           liveDeckEpoch := 4, bottomTraceRefreshed := true, microRehearsalPassed := true }).isNone == true

#guard attributeAssayOutcome
         { preGateCertified := true, acousticNormal := true, scheduleWindowsRespected := true,
           tactileSeatedCleanly := true, posControlPassed := true, negControlBlankClean := true,
           spectralResidualPermille := 40, maxResidualPermille := 100,
           precursorOverlapPermille := 25, maxOverlapPermille := 120,
           signalAboveActivityThresh := false } == .certifiedNegative

-- Wegscheider–Hess cycle closure witnesses: state potential passes, perpetual-motion ML table denied
private def sampleMu : ChemPotential
  | 0 => -12000
  | 1 => -45000
  | 2 => -28000
  | _ => 0

#guard checkCycleClosure (reactionDeltaG sampleMu) 0 [1, 2] == true

private def nonConservativeDg : ReactionEnergyTable
  | 0, 1 => -30000
  | 1, 2 => -15000
  | 2, 0 => 20000
  | _, _ => 0

#guard checkCycleClosure nonConservativeDg 0 [1, 2] == false

-- Gibbs phase rule witnesses: water triple point (C=1, P=3, non-isobaric -> F=0) allowed; P=4 denied
#guard checkGibbsPhaseRule 1 3 true == true
#guard checkGibbsPhaseRule 1 4 true == false
#guard checkGibbsPhaseRule 2 3 false == true
#guard checkGibbsPhaseRule 2 4 false == false

-- Pathway thermodynamic & Eyring ceiling witnesses
private def viablePathway : List ElementaryStepThermo :=
  [ { src := 0, dst := 1, deltaG := -15000, deltaGDagger := 68000 },
    { src := 1, dst := 2, deltaG := -22000, deltaGDagger := 74000 } ]

private def highBarrierPathway : List ElementaryStepThermo :=
  [ { src := 0, dst := 1, deltaG := -15000, deltaGDagger := 135000 },
    { src := 1, dst := 2, deltaG := -22000, deltaGDagger := 74000 } ]

#guard checkPathwayFeasible viablePathway (-5000) 95000 == true
#guard checkPathwayFeasible highBarrierPathway (-5000) 95000 == false
#guard checkPathwayFeasible viablePathway (-50000) 95000 == false

/-! ## 5. `FuzzyRehearsalIR`: Verifiable Fuzzy-Modal Rehearsal Twin, `Π / N` Tail Detection & Auto-Repair -/

/-- Exact fixed-point closed integer interval `[lo, hi]` (nanoliters `nL`, seconds `s`, tenths of `°C`, shear `s⁻¹`). -/
@[ext]
structure FuzzyInterval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def FuzzyInterval.mem (x : Int) (iv : FuzzyInterval) : Prop :=
  iv.lo ≤ x ∧ x ≤ iv.hi

def FuzzyInterval.add (a b : FuzzyInterval) : FuzzyInterval :=
  { lo := a.lo + b.lo, hi := a.hi + b.hi }

def FuzzyInterval.sub (a b : FuzzyInterval) : FuzzyInterval :=
  { lo := a.lo - b.hi, hi := a.hi - b.lo }

def FuzzyInterval.intersect (a b : FuzzyInterval) : Option FuzzyInterval :=
  if max a.lo b.lo ≤ min a.hi b.hi then
    some { lo := max a.lo b.lo, hi := min a.hi b.hi }
  else
    none

theorem fuzzyInterval_add_mem_sound {a b : FuzzyInterval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.add b).mem (x + y) := by
  simp only [FuzzyInterval.mem, FuzzyInterval.add] at *
  omega

theorem fuzzyInterval_sub_mem_sound {a b : FuzzyInterval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.sub b).mem (x - y) := by
  simp only [FuzzyInterval.mem, FuzzyInterval.sub] at *
  omega

theorem fuzzyInterval_intersect_none_disjoint {a b : FuzzyInterval}
    (hnone : FuzzyInterval.intersect a b = none) :
    ∀ x : Int, ¬(a.mem x ∧ b.mem x) := by
  unfold FuzzyInterval.intersect at hnone
  split at hnone
  · contradiction
  · intro x ⟨hxa, hxb⟩
    simp only [FuzzyInterval.mem] at hxa hxb
    omega

/-- Trapezoidal fuzzy quantity `⟨suppLo, coreLo, coreHi, suppHi⟩` over exact scaled integers:
    - `[coreLo, coreHi]` (`α = 1000‰`) is the `1`-cut canonical core.
    - `[suppLo, suppHi]` (`α = 0‰`) is the `0`-cut plausible support envelope. -/
structure FuzzyVal where
  suppLo : Int
  coreLo : Int
  coreHi : Int
  suppHi : Int
  label  : String := "crisp"
  deriving DecidableEq, Repr

def FuzzyVal.wfB (q : FuzzyVal) : Bool :=
  decide (q.suppLo ≤ q.coreLo ∧ q.coreLo ≤ q.coreHi ∧ q.coreHi ≤ q.suppHi)

def FuzzyVal.crisp (v : Int) (lbl : String := "crisp") : FuzzyVal :=
  { suppLo := v, coreLo := v, coreHi := v, suppHi := v, label := lbl }

def FuzzyVal.withTol (v tol : Int) (lbl : String := "tol") : FuzzyVal :=
  let t : Int := if 0 ≤ tol then tol else 0
  { suppLo := v - t, coreLo := v, coreHi := v, suppHi := v + t, label := lbl }

def FuzzyVal.coreInterval (q : FuzzyVal) : FuzzyInterval :=
  { lo := q.coreLo, hi := q.coreHi }

def FuzzyVal.supportInterval (q : FuzzyVal) : FuzzyInterval :=
  { lo := q.suppLo, hi := q.suppHi }

def FuzzyVal.defuzzCore (q : FuzzyVal) : Int :=
  (q.coreLo + q.coreHi) / 2

/-- Outward-rounded conservative permille `α`-cut (`alphaPermille ∈ 0..1000`). -/
def FuzzyVal.alphaCut (q : FuzzyVal) (alphaPermille : Nat) : FuzzyInterval :=
  { lo := q.suppLo + ((q.coreLo - q.suppLo) * min (alphaPermille : Int) 1000) / 1000
    hi := q.suppHi - ((q.suppHi - q.coreHi) * min (alphaPermille : Int) 1000) / 1000 }

theorem fuzzyVal_alphaCut_zero (q : FuzzyVal) :
    q.alphaCut 0 = q.supportInterval := by
  have hm0 : min ((0 : Nat) : Int) 1000 = 0 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.supportInterval, hm0,
                     Int.mul_zero, Int.zero_ediv, Int.add_zero, Int.sub_zero]

theorem fuzzyVal_alphaCut_thousand (q : FuzzyVal) :
    q.alphaCut 1000 = q.coreInterval := by
  have h1 : ((q.coreLo - q.suppLo) * 1000) / 1000 = q.coreLo - q.suppLo :=
    Int.mul_ediv_cancel (q.coreLo - q.suppLo) (by decide)
  have h2 : ((q.suppHi - q.coreHi) * 1000) / 1000 = q.suppHi - q.coreHi :=
    Int.mul_ediv_cancel (q.suppHi - q.coreHi) (by decide)
  have hm : min ((1000 : Nat) : Int) 1000 = 1000 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.coreInterval, hm, h1, h2] <;> omega

/-- Fundamental Antitone Nesting Theorem of `α`-cuts:
    Higher confidence `a2 ≥ a1` yields a strictly nested sub-interval `[q]_{a2} ⊆ [q]_{a1}`. -/
theorem fuzzyVal_alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  intro x hx
  simp only [FuzzyVal.alphaCut, FuzzyInterval.mem] at *
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd1 : 0 ≤ q.coreLo - q.suppLo := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul1 : (q.coreLo - q.suppLo) * min (a1 : Int) 1000 ≤
               (q.coreLo - q.suppLo) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd1
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv1 : ((q.coreLo - q.suppLo) * min (a1 : Int) 1000) / 1000 ≤
               ((q.coreLo - q.suppLo) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul1
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem fuzzyVal_defuzzCore_mem_core (q : FuzzyVal) (hwf : q.wfB = true) :
    q.coreInterval.mem q.defuzzCore := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.coreInterval, FuzzyVal.defuzzCore, FuzzyInterval.mem]
  omega

def FuzzyVal.meet (q1 q2 : FuzzyVal) : Option FuzzyVal :=
  match FuzzyInterval.intersect q1.supportInterval q2.supportInterval with
  | none => none
  | some supp =>
    match FuzzyInterval.intersect q1.coreInterval q2.coreInterval with
    | some core =>
      some { suppLo := supp.lo, coreLo := max supp.lo core.lo,
             coreHi := min supp.hi core.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }
    | none =>
      some { suppLo := supp.lo, coreLo := supp.lo,
             coreHi := supp.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }

theorem fuzzyMeet_none_implies_contradiction {q1 q2 : FuzzyVal}
    (hnone : FuzzyVal.meet q1 q2 = none) :
    ∀ x : Int, ¬(q1.supportInterval.mem x ∧ q2.supportInterval.mem x) := by
  unfold FuzzyVal.meet at hnone
  cases hs : FuzzyInterval.intersect q1.supportInterval q2.supportInterval with
  | none => exact fuzzyInterval_intersect_none_disjoint hs
  | some supp =>
    rw [hs] at hnone
    cases hc : FuzzyInterval.intersect q1.coreInterval q2.coreInterval <;>
      simp [hc] at hnone

def clampFuzzyToCore (q : FuzzyVal) : FuzzyVal :=
  { suppLo := q.coreLo, coreLo := q.coreLo, coreHi := q.coreHi, suppHi := q.coreHi,
    label := q.label ++ "[core]" }

theorem clampFuzzyToCore_wf (q : FuzzyVal) (hwf : q.wfB = true) :
    (clampFuzzyToCore q).wfB = true := by
  simp [FuzzyVal.wfB, clampFuzzyToCore] at *
  omega

/-- Grounded wet-lab fuzzy lexicon constants (`nL`, `s`, `0.1 °C`, `s⁻¹`). -/
def fuzzyRoomTemp : FuzzyVal :=
  { suppLo := 180, coreLo := 210, coreHi := 240, suppHi := 270, label := "~RT" }

def fuzzyColdRoom : FuzzyVal :=
  { suppLo := 20, coreLo := 35, coreHi := 50, suppHi := 80, label := "~cold_room" }

def fuzzyOnIce : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 20, suppHi := 40, label := "~on_ice" }

def fuzzyBody37C : FuzzyVal :=
  { suppLo := 365, coreLo := 368, coreHi := 372, suppHi := 375, label := "~37C" }

def fuzzyOvernight : FuzzyVal :=
  { suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight(8-18h)" }

def fuzzyBrieflyWash : FuzzyVal :=
  { suppLo := 10, coreLo := 20, coreHi := 45, suppHi := 90, label := "~briefly_wash" }

def fuzzyBrieflyDry : FuzzyVal :=
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~briefly_dry" }

def fuzzyImmediatelyLag : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 5, suppHi := 15, label := "~immediately" }

def fuzzyGentlyMix : FuzzyVal :=
  { suppLo := 40, coreLo := 80, coreHi := 160, suppHi := 240, label := "~gently" }

def fuzzyWellMix : FuzzyVal :=
  { suppLo := 180, coreLo := 300, coreHi := 500, suppHi := 750, label := "~mix_well" }

def fuzzyVigorouslyVortex : FuzzyVal :=
  { suppLo := 800, coreLo := 1200, coreHi := 1800, suppHi := 2500, label := "~vigorously" }

/-- Biological cargo shear-fragility classes (`maxShear` in `s⁻¹`). -/
inductive CargoFragility where
  | robustBuffer
  | proteinComplex
  | fragileGenomicOrCell
  deriving DecidableEq, Repr

def CargoFragility.maxShear : CargoFragility → Int
  | .robustBuffer         => 3000
  | .proteinComplex       => 600
  | .fragileGenomicOrCell => 350

structure FuzzyWellSpec where
  wellId    : Nat
  name      : String := ""
  initVolNl : Int
  deadVolNl : Int
  capVolNl  : Int
  sealed    : Bool := false
  frozen    : Bool := false
  sealable  : Bool := true
  isWaste   : Bool := false
  fragility : CargoFragility := .robustBuffer
  deriving DecidableEq, Repr

inductive FuzzyRehearsalStep where
  | pickTip
  | dropTip
  | aspirate (srcId : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
  | dispense (dstId : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
  | transfer (srcId dstId : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
             (lagS : FuzzyVal := FuzzyVal.crisp 0) (maxQuenchLagS : Option Int := none)
  | mix (wellId : Nat) (volNl : FuzzyVal) (shearRate : FuzzyVal) (strokes : FuzzyVal)
  | sealWell (wellId : Nat)
  | thawWell (wellId : Nat)
  | incubate (wellId : Nat) (tempDeciC : FuzzyVal) (durS : FuzzyVal) (evapNlPerHour : Int := 1500)
  deriving DecidableEq, Repr

structure FuzzyRehearsalProg where
  name     : String
  wells    : List FuzzyWellSpec
  steps    : List FuzzyRehearsalStep
  pipMinNl : Int := 1000
  pipMaxNl : Int := 300000
  deriving DecidableEq, Repr

/-- Conservative outward-rounded unsealed thermal evaporation interval (`nL`). -/
def evapInterval (sealed : Bool) (evapNlPerHour : Int) (durIv : FuzzyInterval) : FuzzyInterval :=
  if sealed || evapNlPerHour ≤ 0 then
    { lo := 0, hi := 0 }
  else
    { lo := (evapNlPerHour * max 0 durIv.lo) / 3600
      hi := (evapNlPerHour * max 0 durIv.hi + 3599) / 3600 }

/-- Enclosure soundness of `evapInterval`: for every concrete duration `t ∈ durIv` (`0 ≤ t`),
    actual integer evaporation loss `(rate * t) / 3600` lies inside `evapInterval sealed rate durIv`. -/
theorem evapInterval_sound (sealed : Bool) (rate t : Int) (durIv : FuzzyInterval)
    (ht0 : 0 ≤ t) (ht : durIv.mem t) :
    (evapInterval sealed rate durIv).mem
      (if sealed || rate ≤ 0 then 0 else (rate * t) / 3600) := by
  unfold evapInterval
  by_cases hcond : (sealed || decide (rate ≤ 0)) = true
  · simp [hcond, FuzzyInterval.mem]
  · simp [hcond, FuzzyInterval.mem]
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hcond
    have hrate : 0 ≤ rate := by omega
    simp only [FuzzyInterval.mem] at ht
    have hlo_t : max 0 durIv.lo ≤ t := by omega
    have hhi_t : t ≤ max 0 durIv.hi := by omega
    have hm1 : rate * max 0 durIv.lo ≤ rate * t :=
      Int.mul_le_mul_of_nonneg_left hlo_t hrate
    have hm2_base : rate * t ≤ rate * max 0 durIv.hi :=
      Int.mul_le_mul_of_nonneg_left hhi_t hrate
    have hm2 : rate * t ≤ rate * max 0 durIv.hi + 3599 := by omega
    exact ⟨Int.ediv_le_ediv (by decide) hm1, Int.ediv_le_ediv (by decide) hm2⟩

structure FuzzyWellRuntime where
  volNl     : FuzzyInterval
  deadVolNl : Int
  capVolNl  : Int
  sealed    : Bool
  frozen    : Bool
  sealable  : Bool
  isWaste   : Bool
  fragility : CargoFragility
  deriving DecidableEq, Repr

inductive FuzzyTipRuntime where
  | noTip
  | mountedTip (pistonIv : FuzzyInterval) (liquidIv : FuzzyInterval)
  deriving DecidableEq, Repr

structure FuzzyDeckRuntime where
  wells    : List (Nat × FuzzyWellRuntime)
  tip      : FuzzyTipRuntime
  pipMinNl : Int
  pipMaxNl : Int
  deriving DecidableEq, Repr

def initFuzzyWellRuntime (w : FuzzyWellSpec) : FuzzyWellRuntime :=
  { volNl     := { lo := w.initVolNl, hi := w.initVolNl }
    deadVolNl := w.deadVolNl
    capVolNl  := w.capVolNl
    sealed    := w.sealed
    frozen    := w.frozen
    sealable  := w.sealable
    isWaste   := w.isWaste
    fragility := w.fragility }

def findFuzzyWell (st : List (Nat × FuzzyWellRuntime)) (wid : Nat) : Option FuzzyWellRuntime :=
  (st.find? (fun p => p.1 == wid)).map Prod.snd

def updateFuzzyWell (st : List (Nat × FuzzyWellRuntime)) (wid : Nat) (ws : FuzzyWellRuntime) :
    List (Nat × FuzzyWellRuntime) :=
  st.map (fun p => if p.1 == wid then (wid, ws) else p)

/-- Execute one `FuzzyRehearsalStep` over the abstract `α`-cut deck twin. -/
def stepFuzzyRehearsalAtAlpha (alphaPermille : Nat) (deck : FuzzyDeckRuntime)
    (step : FuzzyRehearsalStep) : Except RegimeViolation FuzzyDeckRuntime :=
  match step with
  | .pickTip =>
    match deck.tip with
    | .noTip => .ok { deck with tip := .mountedTip { lo := 0, hi := 0 } { lo := 0, hi := 0 } }
    | .mountedTip _ _ =>
      .error { rule := "fuzzy_pick_tip_requires_empty_mount",
               detail := "cannot pickTip while a tip is already mounted" }

  | .dropTip =>
    match deck.tip with
    | .noTip =>
      .error { rule := "fuzzy_drop_tip_requires_mounted_tip",
               detail := "cannot dropTip when no tip is mounted" }
    | .mountedTip pv _ =>
      if pv.hi > 0 || pv.lo < 0 then
        .error { rule := "fuzzy_drop_tip_nonempty_barrel",
                 detail := s!"cannot dropTip with non-zero piston volume [{pv.lo}, {pv.hi}] nL" }
      else
        .ok { deck with tip := .noTip }

  | .aspirate srcId vol pipTol =>
    if !vol.wfB then
      .error { rule := "fuzzy_malformed_trapezoid", detail := s!"malformed FuzzyVal on aspirate({srcId})" }
    else
      match deck.tip, findFuzzyWell deck.wells srcId with
      | .noTip, _ =>
        .error { rule := "fuzzy_tip_present", detail := "aspirate requires a mounted tip" }
      | _, none =>
        .error { rule := "fuzzy_known_well_id", detail := s!"undeclared source well {srcId}" }
      | .mountedTip pv lv, some src =>
        if src.frozen then
          .error { rule := "fuzzy_thawed_before_pipetting", detail := s!"source well {srcId} is frozen" }
        else if src.sealed then
          .error { rule := "fuzzy_unsealed_before_pipetting", detail := s!"source well {srcId} is sealed" }
        else if src.isWaste then
          .error { rule := "fuzzy_no_aspirate_from_waste", detail := s!"cannot aspirate from waste well {srcId}" }
        else
          let tol : Int := max 0 pipTol
          let baseIv := vol.alphaCut alphaPermille
          let effIv : FuzzyInterval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
          let newPiston := pv.add baseIv
          let newLiquid := lv.add effIv
          let newSrcVol := src.volNl.sub effIv
          if effIv.lo < deck.pipMinNl || effIv.hi > deck.pipMaxNl then
            .error { rule := "fuzzy_pipette_volume_range",
                     detail := s!"aspirate envelope [{effIv.lo}, {effIv.hi}] nL outside [{deck.pipMinNl}, {deck.pipMaxNl}]" }
          else if newLiquid.hi > deck.pipMaxNl then
            .error { rule := "fuzzy_pipette_barrel_capacity",
                     detail := s!"barrel max {newLiquid.hi} nL exceeds pipMax {deck.pipMaxNl} nL" }
          else if newSrcVol.lo < src.deadVolNl then
            .error { rule := "fuzzy_source_dead_volume_underflow",
                     detail := s!"well {srcId} post-aspirate min {newSrcVol.lo} nL < deadVol {src.deadVolNl} nL at α={alphaPermille}‰" }
          else
            .ok { deck with
                  wells := updateFuzzyWell deck.wells srcId { src with volNl := newSrcVol }
                  tip   := .mountedTip newPiston newLiquid }

  | .dispense dstId vol pipTol =>
    if !vol.wfB then
      .error { rule := "fuzzy_malformed_trapezoid", detail := s!"malformed FuzzyVal on dispense({dstId})" }
    else
      match deck.tip, findFuzzyWell deck.wells dstId with
      | .noTip, _ =>
        .error { rule := "fuzzy_tip_present", detail := "dispense requires a mounted tip" }
      | _, none =>
        .error { rule := "fuzzy_known_well_id", detail := s!"undeclared dest well {dstId}" }
      | .mountedTip pv lv, some dst =>
        if dst.frozen then
          .error { rule := "fuzzy_thawed_before_pipetting", detail := s!"dest well {dstId} is frozen" }
        else if dst.sealed then
          .error { rule := "fuzzy_unsealed_before_pipetting", detail := s!"dest well {dstId} is sealed" }
        else
          let tol : Int := max 0 pipTol
          let baseIv := vol.alphaCut alphaPermille
          let effIv : FuzzyInterval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
          let nextPivLo : Int := pv.lo - baseIv.hi
          let nextPivHi : Int := pv.hi - baseIv.lo
          if effIv.lo < deck.pipMinNl || effIv.hi > deck.pipMaxNl then
            .error { rule := "fuzzy_pipette_volume_range",
                     detail := s!"dispense envelope [{effIv.lo}, {effIv.hi}] nL outside [{deck.pipMinNl}, {deck.pipMaxNl}]" }
          else if nextPivLo < 0 then
            .error { rule := "fuzzy_enough_barrel_liquid",
                     detail := s!"barrel underflow on dispense into well {dstId}: min piston {pv.lo} < max dispense {baseIv.hi}" }
          else
            let fullBlowout := nextPivLo == 0 && nextPivHi == 0
            let deliveredIv : FuzzyInterval := if fullBlowout then lv else effIv
            let nextLiv : FuzzyInterval :=
              if fullBlowout then { lo := 0, hi := 0 }
              else { lo := max 0 (lv.lo - effIv.hi), hi := max 0 (lv.hi - effIv.lo) }
            if !fullBlowout && lv.lo < effIv.hi then
              .error { rule := "fuzzy_multi_dispense_tolerance_underflow",
                       detail := s!"multi-dispense barrel min {lv.lo} nL < worst-case stroke {effIv.hi} nL without disposal reserve" }
            else
              let newDstVol := dst.volNl.add deliveredIv
              if newDstVol.hi > dst.capVolNl then
                .error { rule := "fuzzy_well_capacity_overflow",
                         detail := s!"well {dstId} post-dispense max {newDstVol.hi} nL > cap {dst.capVolNl} nL at α={alphaPermille}‰" }
              else
                .ok { deck with
                      wells := updateFuzzyWell deck.wells dstId { dst with volNl := newDstVol }
                      tip   := .mountedTip { lo := nextPivLo, hi := max 0 nextPivHi } nextLiv }

  | .transfer srcId dstId vol pipTol lag maxLagOpt =>
    if !vol.wfB || !lag.wfB then
      .error { rule := "fuzzy_malformed_trapezoid", detail := s!"malformed FuzzyVal on transfer({srcId}->{dstId})" }
    else if srcId == dstId then
      .error { rule := "fuzzy_distinct_transfer_wells", detail := s!"self-transfer on well {srcId} disallowed" }
    else
      match deck.tip, findFuzzyWell deck.wells srcId, findFuzzyWell deck.wells dstId with
      | .noTip, _, _ =>
        .error { rule := "fuzzy_tip_present", detail := "transfer requires a mounted tip" }
      | _, none, _ =>
        .error { rule := "fuzzy_known_well_id", detail := s!"undeclared source well {srcId}" }
      | _, _, none =>
        .error { rule := "fuzzy_known_well_id", detail := s!"undeclared dest well {dstId}" }
      | .mountedTip pv _, some src, some dst =>
        if pv.hi > 0 then
          .error { rule := "fuzzy_transfer_requires_empty_barrel",
                   detail := "atomic transfer requires an empty pipette barrel" }
        else if src.frozen || dst.frozen then
          .error { rule := "fuzzy_thawed_before_pipetting", detail := "cannot transfer with frozen well" }
        else if src.sealed || dst.sealed then
          .error { rule := "fuzzy_unsealed_before_pipetting", detail := "cannot transfer across sealed well" }
        else if src.isWaste then
          .error { rule := "fuzzy_no_aspirate_from_waste", detail := s!"cannot transfer from waste well {srcId}" }
        else
          let tol : Int := max 0 pipTol
          let baseIv := vol.alphaCut alphaPermille
          let effIv : FuzzyInterval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
          let newSrcVol := src.volNl.sub effIv
          let newDstVol := dst.volNl.add effIv
          if effIv.lo < deck.pipMinNl || effIv.hi > deck.pipMaxNl then
            .error { rule := "fuzzy_pipette_volume_range",
                     detail := s!"transfer envelope [{effIv.lo}, {effIv.hi}] nL outside [{deck.pipMinNl}, {deck.pipMaxNl}]" }
          else if newSrcVol.lo < src.deadVolNl then
            .error { rule := "fuzzy_source_dead_volume_underflow",
                     detail := s!"well {srcId} post-transfer min {newSrcVol.lo} nL < deadVol {src.deadVolNl} nL at α={alphaPermille}‰" }
          else if newDstVol.hi > dst.capVolNl then
            .error { rule := "fuzzy_well_capacity_overflow",
                     detail := s!"well {dstId} post-transfer max {newDstVol.hi} nL > cap {dst.capVolNl} nL at α={alphaPermille}‰" }
          else
            match maxLagOpt with
            | some maxLag =>
              let lagHi := (lag.alphaCut alphaPermille).hi
              if lagHi > maxLag then
                .error { rule := "fuzzy_quench_lag_exceeded",
                         detail := s!"transfer/quench lag {lagHi} s exceeds deadline {maxLag} s at α={alphaPermille}‰" }
              else
                let w1 := updateFuzzyWell deck.wells srcId { src with volNl := newSrcVol }
                let w2 := updateFuzzyWell w1 dstId { dst with volNl := newDstVol }
                .ok { deck with wells := w2 }
            | none =>
              let w1 := updateFuzzyWell deck.wells srcId { src with volNl := newSrcVol }
              let w2 := updateFuzzyWell w1 dstId { dst with volNl := newDstVol }
              .ok { deck with wells := w2 }

  | .mix wid vol shear strokes =>
    if !vol.wfB || !shear.wfB || !strokes.wfB then
      .error { rule := "fuzzy_malformed_trapezoid", detail := s!"malformed FuzzyVal on mix({wid})" }
    else
      match deck.tip, findFuzzyWell deck.wells wid with
      | .noTip, _ =>
        .error { rule := "fuzzy_tip_present", detail := "mix requires a mounted tip" }
      | _, none =>
        .error { rule := "fuzzy_known_well_id", detail := s!"undeclared well {wid}" }
      | .mountedTip _ _, some ws =>
        if ws.frozen then
          .error { rule := "fuzzy_thawed_before_pipetting", detail := s!"cannot mix frozen well {wid}" }
        else if ws.sealed then
          .error { rule := "fuzzy_unsealed_before_pipetting", detail := s!"cannot mix sealed well {wid}" }
        else
          let volIv := vol.alphaCut alphaPermille
          let shearIv := shear.alphaCut alphaPermille
          let strokeIv := strokes.alphaCut alphaPermille
          if volIv.lo < deck.pipMinNl || volIv.hi > deck.pipMaxNl then
            .error { rule := "fuzzy_pipette_volume_range",
                     detail := s!"mix stroke volume [{volIv.lo}, {volIv.hi}] nL outside pipette bounds" }
          else if ws.volNl.lo < ws.deadVolNl + volIv.hi then
            .error { rule := "fuzzy_mix_dead_volume_underflow",
                     detail := s!"well {wid} min volume {ws.volNl.lo} nL insufficient for mix stroke {volIv.hi} nL + deadVol {ws.deadVolNl} nL" }
          else if shearIv.hi > ws.fragility.maxShear then
            .error { rule := "fuzzy_cargo_shear_exceeded",
                     detail := s!"mix shear {shearIv.hi} s⁻¹ exceeds cargo limit {ws.fragility.maxShear} s⁻¹ on well {wid}" }
          else if strokeIv.lo < 2 then
            .error { rule := "fuzzy_insufficient_mix_strokes",
                     detail := s!"mix stroke lower bound {strokeIv.lo} < 2 on well {wid}" }
          else
            .ok deck

  | .sealWell wid =>
    match findFuzzyWell deck.wells wid with
    | none => .error { rule := "fuzzy_known_well_id", detail := s!"undeclared well {wid}" }
    | some ws =>
      if !ws.sealable then
        .error { rule := "fuzzy_well_not_sealable",
                 detail := s!"well {wid} requires aerobic/gas-permeable open state and cannot be sealed" }
      else if ws.sealed then
        .error { rule := "fuzzy_already_sealed", detail := s!"well {wid} is already sealed" }
      else
        .ok { deck with wells := updateFuzzyWell deck.wells wid { ws with sealed := true } }

  | .thawWell wid =>
    match findFuzzyWell deck.wells wid with
    | none => .error { rule := "fuzzy_known_well_id", detail := s!"undeclared well {wid}" }
    | some ws =>
      if !ws.frozen then
        .error { rule := "fuzzy_thaw_requires_frozen", detail := s!"well {wid} is already thawed" }
      else
        .ok { deck with wells := updateFuzzyWell deck.wells wid { ws with frozen := false } }

  | .incubate wid temp dur evapRate =>
    if !temp.wfB || !dur.wfB then
      .error { rule := "fuzzy_malformed_trapezoid", detail := s!"malformed FuzzyVal on incubate({wid})" }
    else
      match findFuzzyWell deck.wells wid with
      | none => .error { rule := "fuzzy_known_well_id", detail := s!"undeclared well {wid}" }
      | some ws =>
        let tempIv := temp.alphaCut alphaPermille
        let durIv := dur.alphaCut alphaPermille
        if durIv.lo < 0 then
          .error { rule := "fuzzy_negative_duration", detail := s!"negative incubation duration on well {wid}" }
        else if tempIv.hi ≥ 800 && !ws.sealed then
          .error { rule := "fuzzy_high_temp_requires_seal",
                   detail := s!"incubation temp {tempIv.hi} deci-°C (>= 80.0°C) requires sealed well {wid}" }
        else
          let evIv := evapInterval ws.sealed evapRate durIv
          let newVol := ws.volNl.sub evIv
          if newVol.lo < ws.deadVolNl then
            .error { rule := "fuzzy_evaporation_dead_volume_underflow",
                     detail := s!"well {wid} unsealed evaporation at α={alphaPermille}‰ leaves min {newVol.lo} nL < deadVol {ws.deadVolNl} nL" }
          else
            .ok { deck with wells := updateFuzzyWell deck.wells wid { ws with volNl := newVol } }

/-- Roll out an entire `FuzzyRehearsalProg` at confidence level `alphaPermille ∈ [0, 1000]`. -/
def runFuzzyRehearsalAtAlpha (alphaPermille : Nat) (prog : FuzzyRehearsalProg) :
    Except RegimeViolation FuzzyDeckRuntime := do
  if !(0 < prog.pipMinNl && prog.pipMinNl ≤ prog.pipMaxNl) then
    throw { rule := "fuzzy_invalid_pipette_bounds", detail := "invalid [pipMinNl, pipMaxNl]" }
  for w in prog.wells do
    if !(0 ≤ w.initVolNl && w.initVolNl ≤ w.capVolNl && 0 ≤ w.deadVolNl && w.deadVolNl ≤ w.capVolNl) then
      throw { rule := "fuzzy_invalid_initial_well_bounds",
              detail := s!"invalid initial bounds on well {w.wellId}" }
  let initDeck : FuzzyDeckRuntime :=
    { wells    := prog.wells.map (fun w => (w.wellId, initFuzzyWellRuntime w))
      tip      := .noTip
      pipMinNl := prog.pipMinNl
      pipMaxNl := prog.pipMaxNl }
  let endDeck ← prog.steps.foldlM (stepFuzzyRehearsalAtAlpha alphaPermille) initDeck
  match endDeck.tip with
  | .noTip => pure endDeck
  | .mountedTip _ _ =>
    throw { rule := "fuzzy_tip_left_mounted_at_end",
            detail := "protocol finished without dropping mounted tip" }

/-! ### Auto-Narrowing, Automatic `.sealWell` Insertion & 4-Valued `Π / N` Rehearsal Classifier -/

def narrowFuzzyStepToCore : FuzzyRehearsalStep → FuzzyRehearsalStep
  | .pickTip => .pickTip
  | .dropTip => .dropTip
  | .aspirate s v tol => .aspirate s (clampFuzzyToCore v) tol
  | .dispense d v tol => .dispense d (clampFuzzyToCore v) tol
  | .transfer s d v tol lag ml =>
      .transfer s d (clampFuzzyToCore v) tol (clampFuzzyToCore lag) ml
  | .mix w v sh st =>
      .mix w (clampFuzzyToCore v) (clampFuzzyToCore sh) (clampFuzzyToCore st)
  | .sealWell w => .sealWell w
  | .thawWell w => .thawWell w
  | .incubate w t d ev => .incubate w (clampFuzzyToCore t) (clampFuzzyToCore d) ev

def narrowFuzzyRehearsalToCore (prog : FuzzyRehearsalProg) : FuzzyRehearsalProg :=
  { prog with
    name  := prog.name ++ " [Core-Narrowed]"
    steps := prog.steps.map narrowFuzzyStepToCore }

def stepTouchesPipetteWell (wid : Nat) : FuzzyRehearsalStep → Bool
  | .aspirate s _ _        => s == wid
  | .dispense d _ _        => d == wid
  | .transfer s d _ _ _ _  => s == wid || d == wid
  | .mix w _ _ _           => w == wid
  | _                      => false

def insertSealsAux (sealableWells : List Nat) (alreadySealed : List Nat) :
    List FuzzyRehearsalStep → List FuzzyRehearsalStep
  | [] => []
  | .sealWell w :: rest =>
    .sealWell w :: insertSealsAux sealableWells (w :: alreadySealed) rest
  | .incubate w t d ev :: rest =>
    let canAutoSeal :=
      sealableWells.any (· == w) &&
      !(alreadySealed.any (· == w)) &&
      !(rest.any (stepTouchesPipetteWell w))
    if canAutoSeal then
      .sealWell w :: .incubate w t d ev :: insertSealsAux sealableWells (w :: alreadySealed) rest
    else
      .incubate w t d ev :: insertSealsAux sealableWells alreadySealed rest
  | st :: rest =>
    st :: insertSealsAux sealableWells alreadySealed rest

/-- Insert `.sealWell wid` immediately prior to unsealed terminal `incubate` steps on sealable wells. -/
def insertPreIncubateSeals (prog : FuzzyRehearsalProg) : FuzzyRehearsalProg :=
  let sealable := prog.wells.filter (fun w => w.sealable) |>.map (·.wellId)
  let initSealed := prog.wells.filter (fun w => w.sealed) |>.map (·.wellId)
  { prog with
    name  := prog.name ++ " [Auto-Sealed]"
    steps := insertSealsAux sealable initSealed prog.steps }

def fuzzyRehearsalSlackS (steps : List FuzzyRehearsalStep) : Int :=
  steps.foldl (fun acc s =>
    match s with
    | .incubate _ _ dur _ =>
      let sp : Int := dur.suppHi - dur.suppLo
      if 0 < sp then acc + sp else acc
    | _ => acc) 0

/-- 4-valued `Π / N` rehearsal verdict distinguishing support-safe, core-narrowable,
    seal-repairable, and necessarily-unsafe protocols. -/
inductive FuzzyRehearsalVerdict where
  | necessarilySafe (preservedSlackS : Int)
  | coreSafeNeedsNarrowing (tailRule : String) (narrowedProg : FuzzyRehearsalProg)
  | sealRepairable (hazardRule : String) (sealedProg : FuzzyRehearsalProg)
  | necessarilyUnsafe (violation : RegimeViolation)
  deriving DecidableEq, Repr

def rehearseFuzzyProtocol (prog : FuzzyRehearsalProg) : FuzzyRehearsalVerdict :=
  match runFuzzyRehearsalAtAlpha 0 prog with
  | .ok _ => .necessarilySafe (fuzzyRehearsalSlackS prog.steps)
  | .error supportViol =>
    let narrowed := narrowFuzzyRehearsalToCore prog
    match runFuzzyRehearsalAtAlpha 0 narrowed with
    | .ok _ => .coreSafeNeedsNarrowing supportViol.rule narrowed
    | .error coreViol =>
      let sealedProg := insertPreIncubateSeals prog
      match runFuzzyRehearsalAtAlpha 0 sealedProg with
      | .ok _ => .sealRepairable supportViol.rule sealedProg
      | .error _ => .necessarilyUnsafe coreViol

/-- Automatic protocol repair pass (`autoSealOrNarrow`):
    - Returns `some prog` if already `0`-cut `necessarilySafe`;
    - Prefers `.sealWell` insertion (`insertPreIncubateSeals`) whenever sealing resolves the `0`-cut
      evaporation/thermal hazard while preserving the full `0`-cut duration scheduling window;
    - Otherwise falls back to `1`-cut core narrowing (`narrowFuzzyRehearsalToCore`) when certified safe;
    - Returns `none` when `necessarilyUnsafe`. -/
def autoSealOrNarrow (prog : FuzzyRehearsalProg) : Option FuzzyRehearsalProg :=
  match runFuzzyRehearsalAtAlpha 0 prog with
  | .ok _ => some prog
  | .error _ =>
    let sealedProg := insertPreIncubateSeals prog
    match runFuzzyRehearsalAtAlpha 0 sealedProg with
    | .ok _ => some sealedProg
    | .error _ =>
      let narrowed := narrowFuzzyRehearsalToCore prog
      match runFuzzyRehearsalAtAlpha 0 narrowed with
      | .ok _ => some narrowed
      | .error _ => none

/-! ### Machine-Checked Soundness Meta-Theorems (Kernel-Verified Proofs) -/

theorem rehearse_necessarilySafe_sound (prog : FuzzyRehearsalProg) {slack : Int}
    (hok : rehearseFuzzyProtocol prog = .necessarilySafe slack) :
    (∃ stEnd, runFuzzyRehearsalAtAlpha 0 prog = .ok stEnd) ∧
    slack = fuzzyRehearsalSlackS prog.steps := by
  unfold rehearseFuzzyProtocol at hok
  cases h0 : runFuzzyRehearsalAtAlpha 0 prog with
  | ok stEnd =>
    rw [h0] at hok
    injection hok with hsl
    exact ⟨⟨stEnd, rfl⟩, hsl.symm⟩
  | error sv =>
    rw [h0] at hok
    dsimp only [] at hok
    cases hnar : runFuzzyRehearsalAtAlpha 0 (narrowFuzzyRehearsalToCore prog) with
    | ok _ => rw [hnar] at hok; contradiction
    | error _ =>
      rw [hnar] at hok
      dsimp only [] at hok
      cases hseal : runFuzzyRehearsalAtAlpha 0 (insertPreIncubateSeals prog) <;>
        (rw [hseal] at hok; contradiction)

theorem rehearse_coreSafeNarrowing_sound (prog : FuzzyRehearsalProg)
    {rule : String} {narrowed : FuzzyRehearsalProg}
    (hok : rehearseFuzzyProtocol prog = .coreSafeNeedsNarrowing rule narrowed) :
    narrowed = narrowFuzzyRehearsalToCore prog ∧
    (∃ stEnd, runFuzzyRehearsalAtAlpha 0 narrowed = .ok stEnd) := by
  unfold rehearseFuzzyProtocol at hok
  cases h0 : runFuzzyRehearsalAtAlpha 0 prog with
  | ok _ => rw [h0] at hok; contradiction
  | error sv =>
    rw [h0] at hok
    dsimp only [] at hok
    cases hnar : runFuzzyRehearsalAtAlpha 0 (narrowFuzzyRehearsalToCore prog) with
    | ok stNar =>
      rw [hnar] at hok
      injection hok with _ hprog
      subst hprog
      exact ⟨rfl, ⟨stNar, hnar⟩⟩
    | error _ =>
      rw [hnar] at hok
      dsimp only [] at hok
      cases hseal : runFuzzyRehearsalAtAlpha 0 (insertPreIncubateSeals prog) <;>
        (rw [hseal] at hok; contradiction)

theorem rehearse_sealRepairable_sound (prog : FuzzyRehearsalProg)
    {rule : String} {sealedProg : FuzzyRehearsalProg}
    (hok : rehearseFuzzyProtocol prog = .sealRepairable rule sealedProg) :
    sealedProg = insertPreIncubateSeals prog ∧
    (∃ stEnd, runFuzzyRehearsalAtAlpha 0 sealedProg = .ok stEnd) := by
  unfold rehearseFuzzyProtocol at hok
  cases h0 : runFuzzyRehearsalAtAlpha 0 prog with
  | ok _ => rw [h0] at hok; contradiction
  | error sv =>
    rw [h0] at hok
    dsimp only [] at hok
    cases hnar : runFuzzyRehearsalAtAlpha 0 (narrowFuzzyRehearsalToCore prog) with
    | ok _ => rw [hnar] at hok; contradiction
    | error cv =>
      rw [hnar] at hok
      dsimp only [] at hok
      cases hseal : runFuzzyRehearsalAtAlpha 0 (insertPreIncubateSeals prog) with
      | ok stSeal =>
        rw [hseal] at hok
        injection hok with _ hprog
        subst hprog
        exact ⟨rfl, ⟨stSeal, hseal⟩⟩
      | error _ =>
        rw [hseal] at hok
        contradiction

/-- Certified Repair Soundness: EVERY program synthesized by `autoSealOrNarrow` is guaranteed
    to pass full `0`-cut support verification (`N(Safe) = 1`)! -/
theorem autoSealOrNarrow_certified_safe (prog repaired : FuzzyRehearsalProg)
    (hrep : autoSealOrNarrow prog = some repaired) :
    ∃ stEnd, runFuzzyRehearsalAtAlpha 0 repaired = .ok stEnd := by
  unfold autoSealOrNarrow at hrep
  cases h0 : runFuzzyRehearsalAtAlpha 0 prog with
  | ok st0 =>
    rw [h0] at hrep
    injection hrep with heq
    subst heq
    exact ⟨st0, h0⟩
  | error _ =>
    rw [h0] at hrep
    dsimp only [] at hrep
    cases hseal : runFuzzyRehearsalAtAlpha 0 (insertPreIncubateSeals prog) with
    | ok stSeal =>
      rw [hseal] at hrep
      injection hrep with heq
      subst heq
      exact ⟨stSeal, hseal⟩
    | error _ =>
      rw [hseal] at hrep
      dsimp only [] at hrep
      cases hnar : runFuzzyRehearsalAtAlpha 0 (narrowFuzzyRehearsalToCore prog) with
      | ok stNar =>
        rw [hnar] at hrep
        injection hrep with heq
        subst heq
        exact ⟨stNar, hnar⟩
      | error _ =>
        rw [hnar] at hrep
        contradiction

/-! ### Native Lean 4 Embedded `rehearsal_protocol` Syntax & Hygienic Macros -/

section FuzzyRehearsalDSL

declare_syntax_cat rehearsal_qty
syntax "crisp(" term ")"                                   : rehearsal_qty
syntax "tol(" term:max "+-" term:max ")"                   : rehearsal_qty
syntax "trap(" term "," term "," term "," term ";" str ")" : rehearsal_qty
syntax "~" ident                                           : rehearsal_qty

syntax "rqty%" rehearsal_qty : term

macro_rules
  | `(rqty% crisp($e))      => `(FuzzyVal.crisp $e)
  | `(rqty% tol($v +- $t))  => `(FuzzyVal.withTol $v $t)
  | `(rqty% trap($a, $b, $c, $d; $lbl)) =>
      `({ suppLo := $a, coreLo := $b, coreHi := $c, suppHi := $d, label := $lbl : FuzzyVal })
  | `(rqty% ~roomTemp)      => `(fuzzyRoomTemp)
  | `(rqty% ~coldRoom)      => `(fuzzyColdRoom)
  | `(rqty% ~onIce)         => `(fuzzyOnIce)
  | `(rqty% ~body37C)       => `(fuzzyBody37C)
  | `(rqty% ~overnight)     => `(fuzzyOvernight)
  | `(rqty% ~brieflyWash)   => `(fuzzyBrieflyWash)
  | `(rqty% ~brieflyDry)    => `(fuzzyBrieflyDry)
  | `(rqty% ~immediately)   => `(fuzzyImmediatelyLag)
  | `(rqty% ~gently)        => `(fuzzyGentlyMix)
  | `(rqty% ~mixWell)       => `(fuzzyWellMix)
  | `(rqty% ~vigorously)    => `(fuzzyVigorouslyVortex)

declare_syntax_cat rehearsal_step
syntax "pick_tip" : rehearsal_step
syntax "drop_tip" : rehearsal_step
syntax "aspirate_well" term:max "with_vol" rehearsal_qty "pip_tol" term:max : rehearsal_step
syntax "dispense_well" term:max "with_vol" rehearsal_qty "pip_tol" term:max : rehearsal_step
syntax "xfer_well" term:max "->" term:max "with_vol" rehearsal_qty "pip_tol" term:max : rehearsal_step
syntax "xfer_quench_well" term:max "->" term:max "with_vol" rehearsal_qty "pip_tol" term:max "with_lag" rehearsal_qty "quench_deadline" term:max : rehearsal_step
syntax "mix_in_well" term:max "with_vol" rehearsal_qty "with_shear" rehearsal_qty "with_strokes" rehearsal_qty : rehearsal_step
syntax "seal_plate_well" term:max : rehearsal_step
syntax "thaw_plate_well" term:max : rehearsal_step
syntax "incubate_plate_well" term:max "at_temp" rehearsal_qty "for_dur" rehearsal_qty "evap_rate" term:max : rehearsal_step

syntax "rstep%" rehearsal_step : term

macro_rules
  | `(rstep% pick_tip) => `(FuzzyRehearsalStep.pickTip)
  | `(rstep% drop_tip) => `(FuzzyRehearsalStep.dropTip)
  | `(rstep% aspirate_well $s with_vol $v:rehearsal_qty pip_tol $tol) =>
      `(FuzzyRehearsalStep.aspirate $s (rqty% $v) $tol)
  | `(rstep% dispense_well $d with_vol $v:rehearsal_qty pip_tol $tol) =>
      `(FuzzyRehearsalStep.dispense $d (rqty% $v) $tol)
  | `(rstep% xfer_well $s -> $d with_vol $v:rehearsal_qty pip_tol $tol) =>
      `(FuzzyRehearsalStep.transfer $s $d (rqty% $v) $tol)
  | `(rstep% xfer_quench_well $s -> $d with_vol $v:rehearsal_qty pip_tol $tol with_lag $l:rehearsal_qty quench_deadline $dl) =>
      `(FuzzyRehearsalStep.transfer $s $d (rqty% $v) $tol (rqty% $l) (some $dl))
  | `(rstep% mix_in_well $w with_vol $v:rehearsal_qty with_shear $sh:rehearsal_qty with_strokes $st:rehearsal_qty) =>
      `(FuzzyRehearsalStep.mix $w (rqty% $v) (rqty% $sh) (rqty% $st))
  | `(rstep% seal_plate_well $w) =>
      `(FuzzyRehearsalStep.sealWell $w)
  | `(rstep% thaw_plate_well $w) =>
      `(FuzzyRehearsalStep.thawWell $w)
  | `(rstep% incubate_plate_well $w at_temp $t:rehearsal_qty for_dur $d:rehearsal_qty evap_rate $ev) =>
      `(FuzzyRehearsalStep.incubate $w (rqty% $t) (rqty% $d) $ev)

macro "rehearsal_protocol " nm:str
    " pip_bounds " "(" pmin:term "," pmax:term ")"
    " with_wells " "[" ws:term,* "]"
    " do_steps " "[" ss:rehearsal_step,* "]" : term =>
  `({ name     := $nm
      wells    := [ $[$ws],* ]
      steps    := [ $[rstep% $ss],* ]
      pipMinNl := $pmin
      pipMaxNl := $pmax : FuzzyRehearsalProg })

end FuzzyRehearsalDSL

/-! ### Compile-Time `#guard` Witnesses for All 4 `FuzzyRehearsalIR` Regimes -/

/-- Witness 1 (`coreSafeNeedsNarrowing` + `autoSealOrNarrow`):
    Unsealed `~37°C` `~overnight` (`8..18h`, core `12..14h`) 96-well enzyme assay:
    - Initial volume `45,000 nL` (`45.0 µL`), `deadVolNl = 20,000 nL` (`20.0 µL`), `evapRate = 1,500 nL/h`.
    - At `1`-cut Core (`12..14h`), evaporation is `18,000..21,000 nL`, remaining `≥ 24,000 nL ≥ 20,000 nL` (`Π = 1`).
    - At `0`-cut Support (`18h`), evaporation is `27,000 nL`, remaining `18,000 nL < 20,000 nL` (`N < 1`). -/
private def unsealedOvernight96WellAssay : FuzzyRehearsalProg :=
  rehearsal_protocol "Unsealed_37C_Overnight_96Well_Enzyme_Assay"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "plate:A1", initVolNl := 45000, deadVolNl := 20000, capVolNl := 300000,
        sealed := false, sealable := true, fragility := .proteinComplex }
    ]
    do_steps [
      pick_tip,
      mix_in_well 0 with_vol crisp(20000) with_shear ~gently with_strokes trap(3, 4, 5, 6; "3-5_strokes"),
      drop_tip,
      incubate_plate_well 0 at_temp ~body37C for_dur ~overnight evap_rate 1500
    ]

-- Confirm 1-cut Core (`α = 1000‰`) passes while 0-cut Support (`α = 0‰`) evaporates below deadVol!
#guard (runFuzzyRehearsalAtAlpha 1000 unsealedOvernight96WellAssay).isOk == true
#guard (runFuzzyRehearsalAtAlpha 0 unsealedOvernight96WellAssay).isOk == false
#guard (match rehearseFuzzyProtocol unsealedOvernight96WellAssay with
        | .coreSafeNeedsNarrowing rule narrowed =>
            rule == "fuzzy_evaporation_dead_volume_underflow" &&
            (runFuzzyRehearsalAtAlpha 0 narrowed).isOk
        | _ => false) == true
-- `autoSealOrNarrow` inserts `.sealWell 0` on sealable 96-well plate, preserving full 36,000s (10h) overnight slack!
#guard (match autoSealOrNarrow unsealedOvernight96WellAssay with
        | some repaired =>
            (runFuzzyRehearsalAtAlpha 0 repaired).isOk &&
            fuzzyRehearsalSlackS repaired.steps == 36000
        | none => false) == true

/-- Witness 2 (`sealRepairable`):
    Unsealed `90.0°C` (`900 deci-°C`) thermal denaturation fails BOTH `0`-cut and `1`-cut core unsealed,
    and is automatically rescued via `.sealWell` insertion! -/
private def unsealedHighTempDenaturation : FuzzyRehearsalProg :=
  rehearsal_protocol "Unsealed_90C_Denaturation"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "plate:B1", initVolNl := 50000, deadVolNl := 10000, capVolNl := 300000,
        sealed := false, sealable := true }
    ]
    do_steps [
      incubate_plate_well 0 at_temp crisp(900) for_dur crisp(600) evap_rate 3000
    ]

#guard (match rehearseFuzzyProtocol unsealedHighTempDenaturation with
        | .sealRepairable rule sealedProg =>
            rule == "fuzzy_high_temp_requires_seal" &&
            (runFuzzyRehearsalAtAlpha 0 sealedProg).isOk
        | _ => false) == true

/-- Witness 3 (`coreSafeNeedsNarrowing` on Exothermic Quench Tail):
    `~immediately` has `1`-cut core `[0, 5] s` and `0`-cut support `[0, 15] s`; against a `10 s` exothermic
    quench deadline, `1`-cut passes (`5 ≤ 10`) while `0`-cut tail fails (`15 > 10`)! -/
private def exothermicQuenchTailAssay : FuzzyRehearsalProg :=
  rehearsal_protocol "Exothermic_Quench_Tail_Assay"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "res:quench", initVolNl := 500000, deadVolNl := 50000, capVolNl := 15000000 },
      { wellId := 1, name := "plate:C1",   initVolNl := 100000, deadVolNl := 10000, capVolNl := 300000 }
    ]
    do_steps [
      pick_tip,
      xfer_quench_well 0 -> 1 with_vol crisp(50000) pip_tol 1000 with_lag ~immediately quench_deadline 10,
      drop_tip
    ]

#guard (match rehearseFuzzyProtocol exothermicQuenchTailAssay with
        | .coreSafeNeedsNarrowing rule narrowed =>
            rule == "fuzzy_quench_lag_exceeded" &&
            (runFuzzyRehearsalAtAlpha 0 narrowed).isOk
        | _ => false) == true
#guard (match autoSealOrNarrow exothermicQuenchTailAssay with
        | some repaired => (runFuzzyRehearsalAtAlpha 0 repaired).isOk
        | none => false) == true

/-- Witness 4 (`necessarilyUnsafe`):
    Vigorous vortexing (`~vigorously` `[800..2500] s⁻¹`) of fragile genomic DNA (`maxShear = 350 s⁻¹`)
    fails even at the `1`-cut core and cannot be repaired (`autoSealOrNarrow = none`). -/
private def shearedGenomicDnaRehearsal : FuzzyRehearsalProg :=
  rehearsal_protocol "Sheared_Genomic_DNA_Assay"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "tube:gDNA", initVolNl := 150000, deadVolNl := 10000, capVolNl := 1500000,
        fragility := .fragileGenomicOrCell }
    ]
    do_steps [
      pick_tip,
      mix_in_well 0 with_vol crisp(50000) with_shear ~vigorously with_strokes crisp(5),
      drop_tip
    ]

#guard (match rehearseFuzzyProtocol shearedGenomicDnaRehearsal with
        | .necessarilyUnsafe v => v.rule == "fuzzy_cargo_shear_exceeded"
        | _ => false) == true
#guard (autoSealOrNarrow shearedGenomicDnaRehearsal).isNone == true

/-- Witness 5 (`necessarilySafe`):
    Serial dilution with `±1,500 nL` (`1.5%`) hardware pipette tolerances passes `0`-cut rehearsal! -/
private def fuzzySerialDilutionWitness : FuzzyRehearsalProg :=
  rehearsal_protocol "Fuzzy_Serial_Dilution_Witness"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "res:buffer", initVolNl := 5000000, deadVolNl := 200000, capVolNl := 15000000 },
      { wellId := 1, name := "res:sample", initVolNl := 2000000, deadVolNl := 200000, capVolNl := 15000000 },
      { wellId := 2, name := "plate:A1",   initVolNl := 0,       deadVolNl := 0,      capVolNl := 300000 },
      { wellId := 3, name := "plate:B1",   initVolNl := 0,       deadVolNl := 0,      capVolNl := 300000 }
    ]
    do_steps [
      pick_tip,
      aspirate_well 0 with_vol crisp(100000) pip_tol 1500,
      dispense_well 3 with_vol crisp(100000) pip_tol 1500,
      drop_tip,
      pick_tip,
      aspirate_well 1 with_vol crisp(200000) pip_tol 1500,
      dispense_well 2 with_vol crisp(200000) pip_tol 1500,
      aspirate_well 2 with_vol crisp(100000) pip_tol 1500,
      dispense_well 3 with_vol crisp(100000) pip_tol 1500,
      mix_in_well 3 with_vol crisp(80000) with_shear ~gently with_strokes crisp(3),
      drop_tip
    ]

#guard (match rehearseFuzzyProtocol fuzzySerialDilutionWitness with
        | .necessarilySafe slack => slack == 0
        | _ => false) == true

end LabRehearsalLean
