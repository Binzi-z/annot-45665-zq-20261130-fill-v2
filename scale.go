package fixture

import (
	"math/rand"
	"time"
)

// ScaleResult is one row-replacement comparison for a fixed fixture size. The
// operation counters are field-level deterministic measurements; the durations
// are wall-clock measurements from a single deterministic run on the host.
type ScaleResult struct {
	Field                 int     `json:"field"`
	Size                  int     `json:"size"`
	Updates               int     `json:"updates"`
	FullOps               ElimOps `json:"full_rebuild_ops"`
	IncrementalOps        ElimOps `json:"incremental_ops"`
	FullOpsTotal          int     `json:"full_rebuild_ops_total"`
	IncrementalOpsTotal   int     `json:"incremental_ops_total"`
	FullDurationNS        int64   `json:"full_rebuild_duration_ns"`
	IncrementalDurationNS int64   `json:"incremental_duration_ns"`
	SpeedupWallClock      float64 `json:"speedup_wall_clock"`
	SpeedupOps            float64 `json:"speedup_ops"`
	FinalPivots           []int   `json:"final_pivots"`
	InvariantHeld         bool    `json:"invariant_held"`
}

// ScaleFixture is a deterministic square-matrix row-replacement workload.
type ScaleFixture struct {
	Field   int
	Size    int
	Updates int
	Seed    int64
}

// RunScaleFixture applies the same deterministic sequence of row replacements
// twice: once rebuilding the RREF from scratch after every replacement, once
// reusing the ElimState. Both paths must end at the same pivot set, and the
// incremental path must preserve R*A = E.
//
// The base matrix is upper triangular with unit diagonal, hence invertible on
// every prime field, and each replacement row is adjusted just enough to keep
// the updated matrix full rank. The Sherman-Morrison fast path therefore
// dominates; the general repair path's correctness is covered separately by
// the random invariant tests, which deliberately hit singular transitions.
func RunScaleFixture(fx ScaleFixture) (ScaleResult, error) {
	f := Field{P: fx.Field}
	base := invertibleSquare(fx.Field, fx.Size, fx.Seed)
	replacements := fullRankReplacements(f, base, fx)

	// Reference path: full rebuild after every replacement.
	aFull := base.Clone()
	var fullOps ElimOps
	startFull := time.Now()
	for _, rep := range replacements {
		aFull.Rows[rep.row] = append([]int(nil), rep.newRow...)
		_, ops := FullRebuild(aFull)
		fullOps = addOps(fullOps, ops)
	}
	fullDur := time.Since(startFull)

	// Incremental path: state stays alive across replacements. Invariant
	// checking is kept out of the timed region. ElimState.Ops is cumulative,
	// so per-step deltas are recorded explicitly to avoid double counting.
	state := NewElimState(base)
	var incOps ElimOps
	startInc := time.Now()
	for _, rep := range replacements {
		prev := state.Ops
		next, err := state.ReplaceRow(rep.row, rep.newRow)
		if err != nil {
			return ScaleResult{}, err
		}
		incOps = addOps(incOps, diffOps(next.Ops, prev))
		state = next
	}
	incDur := time.Since(startInc)

	held := true
	if err := state.CheckInvariant(); err != nil {
		held = false
	}
	freshE, _, freshPivots := RREFWithTransform(aFull)
	if !state.E.Equal(freshE) {
		held = false
	}
	return ScaleResult{
		Field:                 fx.Field,
		Size:                  fx.Size,
		Updates:               fx.Updates,
		FullOps:               fullOps,
		IncrementalOps:        incOps,
		FullOpsTotal:          fullOps.Total(),
		IncrementalOpsTotal:   incOps.Total(),
		FullDurationNS:        fullDur.Nanoseconds(),
		IncrementalDurationNS: incDur.Nanoseconds(),
		SpeedupWallClock:      ratio(fullDur.Nanoseconds(), incDur.Nanoseconds()),
		SpeedupOps:            ratio(int64(fullOps.Total()), int64(incOps.Total())),
		FinalPivots:           freshPivots,
		InvariantHeld:         held,
	}, nil
}

type replacement struct {
	row    int
	newRow []int
}

// invertibleSquare returns an upper-triangular matrix with unit diagonal,
// which has determinant 1 over every field. Off-diagonal entries come from a
// seeded generator so the fixture is reproducible.
func invertibleSquare(p, n int, seed int64) Matrix {
	rng := rand.New(rand.NewSource(seed)) //nolint:gosec
	data := make([][]int, n)
	for i := range data {
		data[i] = make([]int, n)
		data[i][i] = 1
		for j := i + 1; j < n; j++ {
			data[i][j] = rng.Intn(p)
		}
	}
	m, err := NewMatrix(Field{P: p}, data)
	if err != nil {
		panic(err)
	}
	return m
}

// fullRankReplacements draws random rows and, when a candidate would make the
// current matrix singular, walks the first entry through the field until the
// Sherman-Morrison denominator 1 + d^T u is non-zero. The walk is bounded by p
// attempts; for an invertible current matrix at least one choice of that entry
// always restores a non-zero denominator.
func fullRankReplacements(f Field, base Matrix, fx ScaleFixture) []replacement {
	rng := rand.New(rand.NewSource(fx.Seed + 999)) //nolint:gosec
	state := NewElimState(base)
	out := make([]replacement, fx.Updates)
	for i := range out {
		k := rng.Intn(fx.Size)
		candidate := randomRow(fx.Field, fx.Size, rng)
		u := state.R.Col(k)
		denom := func(row []int) int {
			delta := 1
			for j := range row {
				d := f.Sub(row[j], state.A.Rows[k][j])
				delta = f.Add(delta, f.Mul(d, u[j]))
			}
			return delta
		}
		tries := 0
		for denom(candidate) == 0 && tries < fx.Field {
			candidate[0] = (candidate[0] + 1) % fx.Field
			tries++
		}
		out[i] = replacement{row: k, newRow: candidate}
		next, err := state.ReplaceRow(k, candidate)
		if err != nil {
			panic(err)
		}
		state = next
	}
	return out
}

func ratio(num, den int64) float64 {
	if den == 0 || num == 0 {
		return 0
	}
	return float64(num) / float64(den)
}

// DefaultScaleFixtures are the sizes reported by cmd/scale.
func DefaultScaleFixtures() []ScaleFixture {
	return []ScaleFixture{
		{Field: 3, Size: 16, Updates: 32, Seed: 42},
		{Field: 5, Size: 32, Updates: 64, Seed: 42},
		{Field: 7, Size: 48, Updates: 96, Seed: 42},
		{Field: 11, Size: 64, Updates: 64, Seed: 42},
	}
}

// randomSquare builds a deterministic n-by-n matrix over GF(p). The seed makes
// every benchmark and scale row reproducible across machines and runs.
func randomSquare(p, n int, seed int64) Matrix {
	rng := rand.New(rand.NewSource(seed)) //nolint:gosec // deterministic synthetic data
	data := make([][]int, n)
	for i := range data {
		data[i] = make([]int, n)
		for j := range data[i] {
			data[i][j] = rng.Intn(p)
		}
	}
	m, err := NewMatrix(Field{P: p}, data)
	if err != nil {
		panic(err)
	}
	return m
}

// randomRow draws one field vector of length n from rng.
func randomRow(p, n int, rng *rand.Rand) []int {
	row := make([]int, n)
	for j := range row {
		row[j] = rng.Intn(p)
	}
	return row
}
