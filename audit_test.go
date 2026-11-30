package fixture

import (
	"encoding/json"
	"os"
	"testing"
)

// assertNoDeterminationForSingles walks every single retained observation and
// asserts it leaves every private coordinate free (no coordinate pinned).
// A single masked row may shrink the fibre without determining a coordinate;
// the task's headline question is whether every private value stays possible.
func assertNoDeterminationForSingles(t *testing.T, s Scenario) {
	t.Helper()
	for _, o := range s.Observations {
		one := WithObservations(s, o)
		rep, brute, err := CrossCheck(one)
		if err != nil {
			t.Fatalf("single observation %v: %v", o, err)
		}
		if len(rep.DeterminedPrivCols) != 0 {
			t.Fatalf("single observation %v already determines private cols %v", o, rep.DeterminedPrivCols)
		}
		if len(brute.DeterminedPrivateCols) != 0 {
			t.Fatalf("single observation %v brute-forces private cols %v", o, brute.DeterminedPrivateCols)
		}
	}
}

func TestParallelPublicationScenario(t *testing.T) {
	s := ParallelPublicationScenario()
	assertNoDeterminationForSingles(t, s)

	rep, brute, err := CrossCheck(s)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Leak {
		t.Fatal("parallel publication must leak jointly")
	}
	if rep.PrivateBlockRank != 2 || rep.FreePrivateDim != 0 {
		t.Fatalf("want full private rank 2 and free dim 0, got rank=%d free=%d",
			rep.PrivateBlockRank, rep.FreePrivateDim)
	}
	if !equalIntSlices(rep.DeterminedPrivCols, s.PrivateCols) {
		t.Fatalf("both private cols must be determined, got %v", rep.DeterminedPrivCols)
	}
	if rep.MinDeterminingSize != 2 || len(rep.RankCertificates) == 0 {
		t.Fatalf("want a size-2 determining group, got size=%d certs=%d",
			rep.MinDeterminingSize, len(rep.RankCertificates))
	}
	for _, cert := range rep.RankCertificates {
		if err := VerifyRankCertificate(s, cert); err != nil {
			t.Fatalf("rank certificate: %v", err)
		}
	}
	// Two independent rows carry no dependence circuit: redundancy and
	// determination are different witnesses.
	if rep.MinCircuitSize != 0 || len(rep.RelationCertificates) != 0 {
		t.Fatalf("independent rows must not yield a circuit, got size=%d", rep.MinCircuitSize)
	}
	// Both private coordinates are pinned: every private pair yields its own
	// output, so all 9 fibres are singletons.
	if brute.DistinctOutputs != 9 {
		t.Fatalf("want 9 distinct outputs across 9 assignments, got %d", brute.DistinctOutputs)
	}
	if brute.MaxFibreSize != 1 || brute.MinFibreSize != 1 {
		t.Fatalf("each fibre should be a singleton, got sizes %v", brute.FibreSizes)
	}
}

func TestCrossAudienceScenario(t *testing.T) {
	s := CrossAudienceScenario()
	// Each audience sees only its own version's row.
	for _, o := range s.Observations {
		one := WithObservations(s, o)
		rep, _, err := CrossCheck(one)
		if err != nil {
			t.Fatal(err)
		}
		if len(rep.DeterminedPrivCols) != 0 {
			t.Fatalf("audience-only view %v must not determine a private col, got %v", o, rep.DeterminedPrivCols)
		}
	}
	rep, _, err := CrossCheck(s)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Leak || !equalIntSlices(rep.DeterminedPrivCols, s.PrivateCols) {
		t.Fatalf("cross-audience joint view must determine both private cols, got %+v", rep)
	}
	if err := VerifyRankCertificate(s, rep.RankCertificates[0]); err != nil {
		t.Fatalf("cross-audience rank certificate: %v", err)
	}
}

func TestRevocationScenario(t *testing.T) {
	s := RevocationScenario()
	rep, err := Audit(s)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Leak {
		t.Fatal("retained legacy projection must keep leaking after withdrawal")
	}
	if rep.MinCircuitSize != 3 {
		t.Fatalf("want minimal circuit of 3 rows, got %d", rep.MinCircuitSize)
	}
	if len(rep.RelationCertificates) == 0 {
		t.Fatal("expected at least one relation certificate")
	}
	for _, cert := range rep.RelationCertificates {
		if err := VerifyRelationCertificate(s, cert); err != nil {
			t.Fatalf("relation certificate failed independent verification: %v\ncert=%+v", err, cert)
		}
		if !equalIntSlices(cert.TouchedPrivateCols, s.PrivateCols) {
			t.Fatalf("circuit must touch both private cols, got %v", cert.TouchedPrivateCols)
		}
	}
	if rep.MinDeterminingSize != 2 || len(rep.RankCertificates) == 0 {
		t.Fatalf("two rows already determine both private cols, got size=%d", rep.MinDeterminingSize)
	}
	for _, cert := range rep.RankCertificates {
		if err := VerifyRankCertificate(s, cert); err != nil {
			t.Fatalf("rank certificate: %v", err)
		}
	}

	// Purging legacy strings restores safety: only the current v2 row remains,
	// whose private block (1,1) leaves both private coordinates undetermined.
	clean := RetainedOnlyCurrent(s, "v2")
	cleanRep, cleanBrute, err := CrossCheck(clean)
	if err != nil {
		t.Fatal(err)
	}
	if len(cleanRep.DeterminedPrivCols) != 0 {
		t.Fatalf("purged state must not determine private cols, got %v", cleanRep.DeterminedPrivCols)
	}
	// Task-level safety is coordinate-wise ("every private value still
	// possible"): each private column must keep the full value set inside
	// every fibre even though a masked row shrinks fibres overall.
	if !equalIntSlices(cleanBrute.AmbiguousPrivateCols, s.PrivateCols) {
		t.Fatalf("purged state must leave every private col ambiguous, got %v", cleanBrute.AmbiguousPrivateCols)
	}
}

func TestFixtureReferenceAndBoundary(t *testing.T) {
	data, err := os.ReadFile("fixture.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Cases []struct {
			ID    string `json:"id"`
			Input struct {
				Field        int     `json:"field"`
				Map          [][]int `json:"map"`
				Observations []int   `json:"observations"`
			} `json:"input"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	wantRefLeak := map[string]bool{"reference": false, "boundary": true}
	for _, tc := range fixture.Cases {
		s := FixtureScenario(tc.Input.Field, tc.Input.Map, tc.Input.Observations)
		rep, brute, err := CrossCheck(s)
		if err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		if rep.Leak != wantRefLeak[tc.ID] {
			t.Fatalf("%s: leak=%v want %v", tc.ID, rep.Leak, wantRefLeak[tc.ID])
		}
		if tc.ID == "boundary" {
			// The two GF(2) rows are independent yet jointly span the private
			// column: determination without a dependence circuit.
			if rep.MinDeterminingSize != 1 {
				t.Fatalf("boundary determining group size = %d, want 1", rep.MinDeterminingSize)
			}
			if err := VerifyRankCertificate(s, rep.RankCertificates[0]); err != nil {
				t.Fatalf("boundary rank certificate: %v", err)
			}
			if rep.MinCircuitSize != 0 {
				t.Fatalf("boundary rows are independent, circuit size must be 0, got %d", rep.MinCircuitSize)
			}
		}
		if brute.TotalAssignments != 2 { // GF(2), one private bit
			t.Fatalf("%s: expected 2 private assignments, got %d", tc.ID, brute.TotalAssignments)
		}
	}
}

func TestCertificateTamperingRejected(t *testing.T) {
	s := RevocationScenario()
	rep, err := Audit(s)
	if err != nil {
		t.Fatal(err)
	}
	rel := rep.RelationCertificates[0]

	// Flip one coefficient: the relation stops cancelling.
	bad := rel
	bad.Coefficients = append([]int(nil), rel.Coefficients...)
	bad.Coefficients[0] = (bad.Coefficients[0] + 1) % s.Field
	if err := VerifyRelationCertificate(s, bad); err == nil {
		t.Fatal("tampered coefficient was accepted")
	}
	// Duplicate a row: the uniqueness check fails.
	dup := rel
	dup.RowIndices = append([]int(nil), rel.RowIndices...)
	dup.RowIndices[1] = dup.RowIndices[0]
	if err := VerifyRelationCertificate(s, dup); err == nil {
		t.Fatal("duplicated circuit row was accepted")
	}
	// Wrong field tag rejected.
	wrongField := rel
	wrongField.Field = rel.Field + 2
	if err := VerifyRelationCertificate(s, wrongField); err == nil {
		t.Fatal("wrong field tag was accepted")
	}

	rank := rep.RankCertificates[0]
	// Tamper with the rank claim: the re-derived rank must catch it.
	badRank := rank
	badRank.Rank = rank.Rank + 1
	if err := VerifyRankCertificate(s, badRank); err == nil {
		t.Fatal("inflated rank claim was accepted")
	}
	// A group missing one row is no longer full rank, so its certificate fails.
	shrunk := rank
	shrunk.RowIndices = shrunk.RowIndices[:len(shrunk.RowIndices)-1]
	shrunk.Observation = shrunk.Observation[:len(shrunk.Observation)-1]
	if err := VerifyRankCertificate(s, shrunk); err == nil {
		t.Fatal("shrunk determining group was accepted")
	}
}

func TestScenarioValidation(t *testing.T) {
	base := ParallelPublicationScenario()
	if err := base.Validate(); err != nil {
		t.Fatalf("base scenario invalid: %v", err)
	}
	bad := base
	bad.Field = 4
	if err := bad.Validate(); err == nil {
		t.Fatal("non-prime field accepted")
	}
	bad = base
	bad.PrivateCols = []int{1} // partition no longer covers all columns
	if err := bad.Validate(); err == nil {
		t.Fatal("incomplete column partition accepted")
	}
	bad = base
	bad.Observations = append(bad.Observations, base.Observations[0])
	if err := bad.Validate(); err == nil {
		t.Fatal("duplicate observation accepted")
	}
	bad = base
	bad.Observations[0].Channel = "ghost"
	if err := bad.Validate(); err == nil {
		t.Fatal("unknown channel accepted")
	}
}

func TestEmptyRetentionIsSafe(t *testing.T) {
	s := WithObservations(RevocationScenario()) // no retained strings
	rep, brute, err := CrossCheck(s)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Leak {
		t.Fatal("empty retention cannot leak")
	}
	if brute.DistinctOutputs != 1 || brute.MinFibreSize != brute.TotalAssignments {
		t.Fatalf("empty retention fibre wrong: %+v", brute)
	}
}
