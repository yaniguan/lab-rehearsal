import Lean.Data.Json
import LabRehearsalLean

/-!
# CLI Differential Runner for `LabRehearsalLean.checkRehearsal`

Reads a JSON batch `{"cases": [...]}` from the file path passed as the first CLI
argument, executes `LabRehearsalLean.checkRehearsal` on every case in exact
tenths-of-a-microliter (`0.1 uL`) integer arithmetic, and prints
`{"results": [...]}` to stdout.
-/

open Lean
open LabRehearsalLean

private def getBoolOr (j : Json) (field : String) (defaultVal : Bool) : Except String Bool := do
  match j.getObjVal? field with
  | .ok v => fromJson? v
  | .error _ => pure defaultVal

private def parseWell (j : Json) : Except String WellState := do
  let wellId ← j.getObjValAs? Nat "wellId"
  let vol ← j.getObjValAs? Nat "vol"
  let cap ← j.getObjValAs? Nat "cap"
  let deadVol ← j.getObjValAs? Nat "deadVol"
  let soluteAmt ← j.getObjValAs? Nat "soluteAmt"
  let hasBuffer ← getBoolOr j "hasBuffer" false
  let hasSample ← getBoolOr j "hasSample" false
  let frozen ← getBoolOr j "frozen" false
  let sealed ← getBoolOr j "sealed" false
  let isWaste ← getBoolOr j "isWaste" false
  let isReagentStock ← getBoolOr j "isReagentStock" false
  pure {
    wellId := wellId
    vol := vol
    cap := cap
    deadVol := deadVol
    soluteAmt := soluteAmt
    hasBuffer := hasBuffer
    hasSample := hasSample
    frozen := frozen
    sealed := sealed
    isWaste := isWaste
    isReagentStock := isReagentStock
  }

private def parseStep (j : Json) : Except String RehearsalStep := do
  let kind ← j.getObjValAs? String "kind"
  match kind with
  | "pickTip" => pure .pickTip
  | "dropTip" => pure .dropTip
  | "aspirate" =>
    let srcId ← j.getObjValAs? Nat "srcId"
    let vol ← j.getObjValAs? Nat "vol"
    pure (.aspirate srcId vol)
  | "dispense" =>
    let dstId ← j.getObjValAs? Nat "dstId"
    let vol ← j.getObjValAs? Nat "vol"
    let airDispense ← getBoolOr j "airDispense" false
    pure (.dispense dstId vol airDispense)
  | "transfer" =>
    let srcId ← j.getObjValAs? Nat "srcId"
    let dstId ← j.getObjValAs? Nat "dstId"
    let vol ← j.getObjValAs? Nat "vol"
    pure (.transfer srcId dstId vol)
  | "mix" =>
    let wellId ← j.getObjValAs? Nat "wellId"
    let vol ← j.getObjValAs? Nat "vol"
    let reps ← j.getObjValAs? Nat "reps"
    pure (.mix wellId vol reps)
  | "incubate" =>
    let wellId ← j.getObjValAs? Nat "wellId"
    let tempC ← j.getObjValAs? Nat "tempC"
    let durSec ← j.getObjValAs? Nat "durSec"
    pure (.incubate wellId tempC durSec)
  | "sealWell" =>
    let wellId ← j.getObjValAs? Nat "wellId"
    pure (.sealWell wellId)
  | "thawWell" =>
    let wellId ← j.getObjValAs? Nat "wellId"
    pure (.thawWell wellId)
  | other => .error s!"unknown RehearsalStep kind: {other}"

private def evalCase (j : Json) : Except String Json := do
  let caseId ← j.getObjValAs? String "id"
  let protoHash ← j.getObjValAs? Nat "protoHash"
  let pipMin ← j.getObjValAs? Nat "pipMin"
  let pipMax ← j.getObjValAs? Nat "pipMax"
  let failedArr ← j.getObjValAs? (Array Nat) "failedHashes"
  let wellsJson ← (j.getObjVal? "wells") >>= Json.getArr?
  let stepsJson ← (j.getObjVal? "steps") >>= Json.getArr?
  let wells ← (wellsJson.mapM parseWell).map Array.toList
  let steps ← (stepsJson.mapM parseStep).map Array.toList
  let deck : DeckState := {
    wells := wells
    tip := .noTip
    pipMin := pipMin
    pipMax := pipMax
    failedHashes := failedArr.toList
  }
  match checkRehearsal deck protoHash steps with
  | .ok sEnd =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("ok", Json.bool true),
      ("rule", Json.null),
      ("detail", Json.null),
      ("totalWellsVolTenths", toJson (totalWellsVol sEnd.wells)),
      ("totalWellsSoluteTenths", toJson (totalWellsSolute sEnd.wells))
    ])
  | .error v =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("ok", Json.bool false),
      ("rule", Json.str v.rule),
      ("detail", Json.str v.detail)
    ])

private def getIntOr (j : Json) (field : String) (defaultVal : Int) : Except String Int := do
  match j.getObjVal? field with
  | .ok v => fromJson? v
  | .error _ => pure defaultVal

private def getStrOr (j : Json) (field : String) (defaultVal : String) : Except String String := do
  match j.getObjVal? field with
  | .ok v => fromJson? v
  | .error _ => pure defaultVal

private def parseFuzzyValJson (j : Json) : Except String FuzzyVal := do
  let suppLo ← j.getObjValAs? Int "suppLo"
  let coreLo ← j.getObjValAs? Int "coreLo"
  let coreHi ← j.getObjValAs? Int "coreHi"
  let suppHi ← j.getObjValAs? Int "suppHi"
  let lbl ← getStrOr j "label" "json"
  pure { suppLo := suppLo, coreLo := coreLo, coreHi := coreHi, suppHi := suppHi, label := lbl }

private def parseFragility (s : String) : Except String CargoFragility :=
  match s with
  | "robustBuffer" => pure .robustBuffer
  | "proteinComplex" => pure .proteinComplex
  | "fragileGenomicOrCell" => pure .fragileGenomicOrCell
  | other => .error s!"unknown CargoFragility: {other}"

private def parseFuzzyWell (j : Json) : Except String FuzzyWellSpec := do
  let wellId ← j.getObjValAs? Nat "wellId"
  let name ← getStrOr j "name" ""
  let initVolNl ← j.getObjValAs? Int "initVolNl"
  let deadVolNl ← j.getObjValAs? Int "deadVolNl"
  let capVolNl ← j.getObjValAs? Int "capVolNl"
  let sealed ← getBoolOr j "sealed" false
  let frozen ← getBoolOr j "frozen" false
  let sealable ← getBoolOr j "sealable" true
  let isWaste ← getBoolOr j "isWaste" false
  let fragStr ← getStrOr j "fragility" "robustBuffer"
  let frag ← parseFragility fragStr
  pure {
    wellId := wellId
    name := name
    initVolNl := initVolNl
    deadVolNl := deadVolNl
    capVolNl := capVolNl
    sealed := sealed
    frozen := frozen
    sealable := sealable
    isWaste := isWaste
    fragility := frag
  }

private def parseFuzzyStep (j : Json) : Except String FuzzyRehearsalStep := do
  let kind ← j.getObjValAs? String "kind"
  match kind with
  | "pickTip" => pure .pickTip
  | "dropTip" => pure .dropTip
  | "aspirate" =>
    let srcId ← j.getObjValAs? Nat "srcId"
    let vol ← (j.getObjVal? "volNl") >>= parseFuzzyValJson
    let tol ← getIntOr j "pipTolNl" 0
    pure (.aspirate srcId vol tol)
  | "dispense" =>
    let dstId ← j.getObjValAs? Nat "dstId"
    let vol ← (j.getObjVal? "volNl") >>= parseFuzzyValJson
    let tol ← getIntOr j "pipTolNl" 0
    pure (.dispense dstId vol tol)
  | "transfer" =>
    let srcId ← j.getObjValAs? Nat "srcId"
    let dstId ← j.getObjValAs? Nat "dstId"
    let vol ← (j.getObjVal? "volNl") >>= parseFuzzyValJson
    let tol ← getIntOr j "pipTolNl" 0
    let lag ← match j.getObjVal? "lagS" with
      | .ok lj => parseFuzzyValJson lj
      | .error _ => pure (FuzzyVal.crisp 0)
    let maxLagOpt ← match j.getObjVal? "maxQuenchLagS" with
      | .ok Json.null => pure none
      | .ok mj => (fromJson? mj : Except String Int).map some
      | .error _ => pure none
    pure (.transfer srcId dstId vol tol lag maxLagOpt)
  | "mix" =>
    let wid ← j.getObjValAs? Nat "wellId"
    let vol ← (j.getObjVal? "volNl") >>= parseFuzzyValJson
    let shear ← (j.getObjVal? "shearRate") >>= parseFuzzyValJson
    let strokes ← (j.getObjVal? "strokes") >>= parseFuzzyValJson
    pure (.mix wid vol shear strokes)
  | "sealWell" =>
    let wid ← j.getObjValAs? Nat "wellId"
    pure (.sealWell wid)
  | "thawWell" =>
    let wid ← j.getObjValAs? Nat "wellId"
    pure (.thawWell wid)
  | "incubate" =>
    let wid ← j.getObjValAs? Nat "wellId"
    let temp ← (j.getObjVal? "tempDeciC") >>= parseFuzzyValJson
    let dur ← (j.getObjVal? "durS") >>= parseFuzzyValJson
    let evap ← getIntOr j "evapNlPerHour" 1500
    pure (.incubate wid temp dur evap)
  | other => .error s!"unknown FuzzyRehearsalStep kind: {other}"

private def evalFuzzyCase (j : Json) : Except String Json := do
  let caseId ← j.getObjValAs? String "id"
  let pipMinNl ← getIntOr j "pipMinNl" 1000
  let pipMaxNl ← getIntOr j "pipMaxNl" 300000
  let wellsJson ← (j.getObjVal? "wells") >>= Json.getArr?
  let stepsJson ← (j.getObjVal? "steps") >>= Json.getArr?
  let wells ← (wellsJson.mapM parseFuzzyWell).map Array.toList
  let steps ← (stepsJson.mapM parseFuzzyStep).map Array.toList
  let prog : FuzzyRehearsalProg := {
    name := caseId
    wells := wells
    steps := steps
    pipMinNl := pipMinNl
    pipMaxNl := pipMaxNl
  }
  let repairedOk := (autoSealOrNarrow prog).isSome
  match rehearseFuzzyProtocol prog with
  | .necessarilySafe slack =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("status", Json.str "NECESSARILY_SAFE"),
      ("slackS", toJson slack),
      ("rule", Json.null),
      ("autoRepaired", Json.bool repairedOk)
    ])
  | .coreSafeNeedsNarrowing rule _ =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("status", Json.str "CORE_SAFE_NEEDS_NARROWING"),
      ("slackS", toJson (0 : Int)),
      ("rule", Json.str rule),
      ("autoRepaired", Json.bool repairedOk)
    ])
  | .sealRepairable rule _ =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("status", Json.str "SEAL_REPAIRABLE"),
      ("slackS", toJson (0 : Int)),
      ("rule", Json.str rule),
      ("autoRepaired", Json.bool repairedOk)
    ])
  | .necessarilyUnsafe v =>
    pure (Json.mkObj [
      ("id", Json.str caseId),
      ("status", Json.str "NECESSARILY_UNSAFE"),
      ("slackS", toJson (0 : Int)),
      ("rule", Json.str v.rule),
      ("autoRepaired", Json.bool repairedOk)
    ])

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--fuzzy", inputPath] =>
    let raw ← IO.FS.readFile inputPath
    let doc ← match Json.parse raw with
      | .ok d => pure d
      | .error err =>
        IO.eprintln s!"JSON parse error: {err}"
        return 2
    let casesArr ← match (doc.getObjVal? "cases") >>= Json.getArr? with
      | .ok arr => pure arr
      | .error err =>
        IO.eprintln s!"Missing cases array: {err}"
        return 2
    match casesArr.mapM evalFuzzyCase with
    | .ok results =>
      let outJson := Json.mkObj [("results", Json.arr results)]
      IO.println outJson.compress
      return 0
    | .error err =>
      IO.eprintln s!"Fuzzy case evaluation error: {err}"
      return 2
  | [inputPath] =>
    let raw ← IO.FS.readFile inputPath
    let doc ← match Json.parse raw with
      | .ok d => pure d
      | .error err =>
        IO.eprintln s!"JSON parse error: {err}"
        return 2
    let casesArr ← match (doc.getObjVal? "cases") >>= Json.getArr? with
      | .ok arr => pure arr
      | .error err =>
        IO.eprintln s!"Missing cases array: {err}"
        return 2
    match casesArr.mapM evalCase with
    | .ok results =>
      let outJson := Json.mkObj [("results", Json.arr results)]
      IO.println outJson.compress
      return 0
    | .error err =>
      IO.eprintln s!"Case evaluation error: {err}"
      return 2
  | _ =>
    IO.eprintln "Usage: lab-rehearsal-check <cases.json>"
    return 1
