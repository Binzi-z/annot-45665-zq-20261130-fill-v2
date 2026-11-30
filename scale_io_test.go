package fixture

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestScaleFixturesInProcess(t *testing.T) {
	for _, fx := range DefaultScaleFixtures() {
		res, err := RunScaleFixture(fx)
		if err != nil {
			t.Fatalf("fixture %+v: %v", fx, err)
		}
		if !res.InvariantHeld {
			t.Fatalf("invariant failed for %+v", fx)
		}
		if res.IncrementalOpsTotal <= 0 || res.FullOpsTotal <= res.IncrementalOpsTotal {
			t.Fatalf("GF(%d) n=%d: expected strict operation savings, full=%d inc=%d",
				fx.Field, fx.Size, res.FullOpsTotal, res.IncrementalOpsTotal)
		}
		if res.SpeedupOps <= 1 {
			t.Fatalf("GF(%d) n=%d: ops speedup %.2f must exceed 1", fx.Field, fx.Size, res.SpeedupOps)
		}
		if len(res.FinalPivots) != fx.Size {
			t.Fatalf("GF(%d) n=%d: want %d final pivots, got %d",
				fx.Field, fx.Size, fx.Size, len(res.FinalPivots))
		}
		// The fast path must dominate the designed full-rank workload.
		if res.IncrementalOps.SMUpdates == 0 {
			t.Fatalf("GF(%d) n=%d: no Sherman-Morrison update recorded", fx.Field, fx.Size)
		}
	}
}

func TestFullRebuildAndOpCounters(t *testing.T) {
	f := Field{P: 3}
	a, _ := NewMatrix(f, [][]int{{1, 1, 0}, {0, 1, 1}, {2, 0, 1}})
	state, ops := FullRebuild(a)
	if err := state.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
	if ops.Total() <= 0 {
		t.Fatal("full rebuild must record field work")
	}
	// diffOps on identical counters is the zero counter.
	if diffOps(ops, ops).Total() != 0 {
		t.Fatal("diffOps of equal counters must be zero")
	}
	grown := addOps(ops, ElimOps{RankOneFMA: 7})
	if grown.RankOneFMA != 7 {
		t.Fatalf("addOps did not accumulate: %+v", grown)
	}
}

func TestLoadScenarioFileShapes(t *testing.T) {
	dir := t.TempDir()

	// Full ScenarioFile.
	full := filepath.Join(dir, "full.json")
	fullPayload := ScenarioFile{Title: "t", Scenario: ParallelPublicationScenario()}
	if err := WriteJSON(full, fullPayload); err != nil {
		t.Fatal(err)
	}
	got, err := LoadScenarioFile(full)
	if err != nil || len(got) != 1 || got[0].Scenario.Field != 3 {
		t.Fatalf("full scenario load failed: %v %+v", err, got)
	}

	// Legacy single object.
	legacy := filepath.Join(dir, "legacy.json")
	if err := os.WriteFile(legacy,
		[]byte(`{"field":2,"map":[[1,1,0],[0,1,1]],"observations":[0,1]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err = LoadScenarioFile(legacy)
	if err != nil || len(got) != 1 || got[0].Scenario.Field != 2 {
		t.Fatalf("legacy single-object load failed: %v", err)
	}

	// Shipped fixture envelope.
	envelope, err := LoadScenarioFile("fixture.json")
	if err != nil || len(envelope) != 2 {
		t.Fatalf("fixture envelope load failed: %v %+v", err, envelope)
	}

	// Garbage input must error rather than panic.
	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadScenarioFile(bad); err == nil {
		t.Fatal("invalid JSON was accepted")
	}
}

func TestBuildAuditFileAndEnumerationBudget(t *testing.T) {
	af, err := BuildAuditFile("x", ParallelPublicationScenario(), true)
	if err != nil {
		t.Fatal(err)
	}
	if af.Exhaustive == nil {
		t.Fatal("small GF(3) form must include exhaustive cross-check")
	}
	if len(af.RankCerts) == 0 {
		t.Fatal("report must carry rank certificates")
	}
	// Round-trip the report through JSON so the documented tags stay valid.
	data, err := json.Marshal(af)
	if err != nil {
		t.Fatal(err)
	}
	var back AuditFile
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	if back.Report.Leak != af.Report.Leak {
		t.Fatal("report JSON round-trip changed the verdict")
	}

	big := ParallelPublicationScenario()
	big.PrivateCols = []int{1, 2, 3, 4, 5, 6, 7, 8}
	if enumerationBudget(big) {
		t.Fatal("nine private columns must exceed the enumeration budget")
	}
	small := ParallelPublicationScenario()
	if !enumerationBudget(small) {
		t.Fatal("two GF(3) private columns must be within budget")
	}
}

func TestWriteJSONStdoutPath(t *testing.T) {
	// Writing to "-" must not error and must not touch the filesystem.
	if err := WriteJSON("-", map[string]int{"ok": 1}); err != nil {
		t.Fatalf("stdout write: %v", err)
	}
}
