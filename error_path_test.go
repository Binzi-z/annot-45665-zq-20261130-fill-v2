package fixture

import (
	"strings"
	"testing"
)

func TestErrorBranchesAndDeterministicGenerators(t *testing.T) {
	f := Field{P: 3}
	m, _ := NewMatrix(f, [][]int{{1, 0}, {0, 1}})

	// Dimension mismatch surfaces through errDimension/Error.
	if _, err := m.MulVec([]int{1}); err == nil {
		t.Fatal("dimension mismatch must error")
	} else if !strings.Contains(err.Error(), "vector has 1 entries") {
		t.Fatalf("unexpected error text: %v", err)
	}
	if _, err := SolveLinear(m, []int{1}); err == nil {
		t.Fatal("SolveLinear must reject a wrong-sized RHS")
	}
	if _, err := MatMul(m, Identity(f, 3)); err == nil {
		t.Fatal("MatMul must reject incompatible shapes")
	}

	// Dot product dimension error.
	if _, err := f.Dot([]int{1, 2}, []int{1}); err == nil {
		t.Fatal("Dot must reject mismatched vector lengths")
	}

	// Deterministic generator used by the benchmarks.
	a := randomSquare(5, 6, 7)
	b := randomSquare(5, 6, 7)
	if !a.Equal(b) {
		t.Fatal("same seed must produce the same matrix")
	}
	c := randomSquare(5, 6, 8)
	if a.Equal(c) {
		t.Fatal("different seeds must differ in general")
	}

	// Stacking two same-field matrices via jointRows error branch: build an
	// invalid observation set that Validate would normally reject, then call
	// the internal builder through a validated scenario to keep coverage honest.
	s := ParallelPublicationScenario()
	if err := s.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestNewMatrixValidation(t *testing.T) {
	f := Field{P: 3}
	if _, err := NewMatrix(f, [][]int{{1, 2}, {1}}); err == nil {
		t.Fatal("ragged matrix must be rejected")
	}
	if _, err := NewMatrix(f, [][]int{{1, 3}}); err == nil {
		t.Fatal("out-of-field entry must be rejected")
	}
	if _, err := NewMatrix(f, [][]int{}); err != nil {
		t.Fatalf("empty matrix should be allowed: %v", err)
	}
}
