package fixture

import (
	"fmt"
	"math/rand"
	"testing"
)

// detLCG is a tiny deterministic generator so the invariant tests are fully
// reproducible without platform-dependent seeding.
type detLCG struct{ state uint64 }

func (g *detLCG) intn(n int) int {
	// Numerical Recipes constants.
	g.state = g.state*6364136223846793005 + 1442695040888963407
	return int((g.state >> 33) % uint64(n))
}

func randomMatrix(f Field, rows, cols int, seed uint64) Matrix {
	g := detLCG{state: seed}
	data := make([][]int, rows)
	for i := range data {
		data[i] = make([]int, cols)
		for j := range data[i] {
			data[i][j] = g.intn(f.P)
		}
	}
	m, err := NewMatrix(f, data)
	if err != nil {
		panic(err)
	}
	return m
}

func TestIncrementalInvariantRandomReplacements(t *testing.T) {
	cases := []struct {
		p, rows, cols int
	}{
		{2, 4, 5}, {3, 6, 6}, {5, 8, 7}, {7, 5, 10}, {11, 10, 8},
	}
	for ci, c := range cases {
		f := Field{P: c.p}
		a := randomMatrix(f, c.rows, c.cols, uint64(ci+1)*7919)
		state := NewElimState(a)
		if err := state.CheckInvariant(); err != nil {
			t.Fatalf("case %d initial: %v", ci, err)
		}
		g := detLCG{state: uint64(ci+1) * 104729}
		for step := 0; step < 40; step++ {
			k := g.intn(c.rows)
			newRow := make([]int, c.cols)
			for j := range newRow {
				newRow[j] = g.intn(c.p)
			}
			next, err := state.ReplaceRow(k, newRow)
			if err != nil {
				t.Fatalf("case %d step %d: %v", ci, step, err)
			}
			// The incremental result must equal a fresh full reduction of the
			// updated matrix, pivot set included.
			freshE, freshR, freshPivots := RREFWithTransform(next.A)
			if !next.E.Equal(freshE) {
				t.Fatalf("case %d step %d: E differs from fresh RREF\ninc=%v\nfresh=%v",
					ci, step, next.E.Rows, freshE.Rows)
			}
			if !equalIntSlices(next.Pivots, freshPivots) {
				t.Fatalf("case %d step %d: pivots %v != %v", ci, step, next.Pivots, freshPivots)
			}
			// R is not unique in general (different operation order), but the
			// invariant R*A=E and R*A equality are the required contracts.
			ra, err := MatMul(freshR, next.A)
			if err != nil || !ra.Equal(freshE) {
				t.Fatalf("case %d step %d: fresh invariant broken", ci, step)
			}
			state = next
		}
	}
}

func TestIncrementalRankTransitions(t *testing.T) {
	f := Field{P: 3}
	// Start rank-deficient; replacement first raises then lowers the rank.
	a, _ := NewMatrix(f, [][]int{
		{1, 1, 0},
		{2, 2, 0},
		{0, 0, 1},
	})
	state := NewElimState(a)
	if len(state.Pivots) != 2 {
		t.Fatalf("initial rank = %d, want 2", len(state.Pivots))
	}
	// Rank increase: make row 1 independent.
	state, err := state.ReplaceRow(1, []int{0, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Pivots) != 3 {
		t.Fatalf("after rank-increasing replacement rank = %d, want 3", len(state.Pivots))
	}
	// Rank decrease: collapse row 2 onto row 0.
	state, err = state.ReplaceRow(2, []int{1, 1, 0})
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Pivots) != 2 {
		t.Fatalf("after rank-decreasing replacement rank = %d, want 2", len(state.Pivots))
	}
	if err := state.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
}

func TestReuseTouchedRowsSparseR(t *testing.T) {
	// A matrix whose initial R stays sparse (already near-reduced): replacing a
	// row must touch only a small number of E rows.
	f := Field{P: 5}
	a, _ := NewMatrix(f, [][]int{
		{1, 2, 0, 0},
		{0, 1, 3, 0},
		{0, 0, 1, 4},
		{0, 0, 0, 1},
	})
	state := NewElimState(a)
	touched := state.TouchedRows(0)
	if touched <= 0 || touched > state.A.RowsCount() {
		t.Fatalf("bad touched-row count %d", touched)
	}
	next, err := state.ReplaceRow(0, []int{1, 0, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := next.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
	if next.Ops.RankOneFMA <= 0 {
		t.Fatal("rank-one update should record field work")
	}
}

func TestIncrementalSingularFallback(t *testing.T) {
	// An invertible GF(5) matrix; a replacement that makes row 0 a duplicate of
	// row 1 forces the Sherman-Morrison denominator to zero and exercises the
	// general rank-one repair, including a rank decrease.
	f := Field{P: 5}
	a, _ := NewMatrix(f, [][]int{
		{1, 2, 0},
		{0, 1, 3},
		{0, 0, 1},
	})
	state := NewElimState(a)
	if len(state.Pivots) != 3 {
		t.Fatalf("initial rank = %d, want 3", len(state.Pivots))
	}
	dup := append([]int(nil), a.Rows[1]...)
	state, err := state.ReplaceRow(0, dup)
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Pivots) != 2 {
		t.Fatalf("after singular replacement rank = %d, want 2", len(state.Pivots))
	}
	if state.Ops.Fallbacks == 0 || state.Ops.SMUpdates != 0 {
		t.Fatalf("want general repair fallback, got SM=%d fallback=%d",
			state.Ops.SMUpdates, state.Ops.Fallbacks)
	}
	if err := state.CheckInvariant(); err != nil {
		t.Fatal(err)
	}

	// A further replacement that restores full rank must leave the general
	// path and then be eligible for the fast path again on later updates.
	state, err = state.ReplaceRow(0, []int{1, 0, 4})
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Pivots) != 3 {
		t.Fatalf("rank did not recover: %d pivots", len(state.Pivots))
	}
	if err := state.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
	state, err = state.ReplaceRow(2, []int{4, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := state.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
}

// scaleFixture is the shared fixture used by the benchmarks and the
// cmd/scale program.
type scaleFixture struct {
	p, n, updates int
}

var benchmarkFixtures = []scaleFixture{
	{3, 16, 32},
	{5, 32, 64},
	{7, 48, 96},
	{11, 64, 64},
}

// BenchmarkFullRebuild eliminates the whole updated matrix for every row
// replacement. Invariant checking lives in the correctness tests, not here, so
// the benchmark measures elimination work only.
func BenchmarkFullRebuild(b *testing.B) {
	for _, fx := range benchmarkFixtures {
		fx := fx
		b.Run(fmt.Sprintf("p%dn%d", fx.p, fx.n), func(b *testing.B) {
			a0 := randomSquare(fx.p, fx.n, 42)
			b.ReportAllocs()
			for iter := 0; iter < b.N; iter++ {
				a := a0.Clone()
				rng := rand.New(rand.NewSource(int64(iter) + 1)) //nolint:gosec
				for u := 0; u < fx.updates; u++ {
					k := rng.Intn(fx.n)
					a.Rows[k] = randomRow(fx.p, fx.n, rng)
					FullRebuild(a)
				}
			}
		})
	}
}

// BenchmarkIncremental keeps the ElimState alive across replacements.
func BenchmarkIncremental(b *testing.B) {
	for _, fx := range benchmarkFixtures {
		fx := fx
		b.Run(fmt.Sprintf("p%dn%d", fx.p, fx.n), func(b *testing.B) {
			a0 := randomSquare(fx.p, fx.n, 42)
			b.ReportAllocs()
			for iter := 0; iter < b.N; iter++ {
				state := NewElimState(a0)
				rng := rand.New(rand.NewSource(int64(iter) + 1)) //nolint:gosec
				for u := 0; u < fx.updates; u++ {
					k := rng.Intn(fx.n)
					var err error
					state, err = state.ReplaceRow(k, randomRow(fx.p, fx.n, rng))
					if err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
