package fixture

import "fmt"

// ElimOps counts the field-level row operations performed by an elimination
// path. The counters make the reuse claim of the incremental eliminator
// auditable: a benchmark can compare them against a full rebuild on the same
// row replacement.
type ElimOps struct {
	RankOneFMA int `json:"rank_one_fma"` // fused multiply-adds in E += u*d^T and R rank-1 updates
	MatVecFMA  int `json:"mat_vec_fma"`  // FMAs in transform*vector products (w = R^T d)
	DotFMA     int `json:"dot_fma"`      // FMAs in scalar inner products (delta = 1 + d^T u)
	RowSwaps   int `json:"row_swaps"`
	RowScales  int `json:"row_scales"`
	RowAdds    int `json:"row_adds"`    // add-scaled row operations (general repair path)
	RowAddFMA  int `json:"row_add_fma"` // field multiplications hidden inside RowAdds
	SMUpdates  int `json:"sherman_morrison_updates"`
	Fallbacks  int `json:"general_repairs"`
}

// Total returns the overall count of field multiplications/additions.
func (o ElimOps) Total() int {
	return o.RankOneFMA + o.MatVecFMA + o.DotFMA + o.RowSwaps +
		o.RowScales + o.RowAdds + o.RowAddFMA
}

// ElimState is the reusable elimination state for a matrix A. It maintains the
// invariant
//
//	R * A = E
//
// where E is the reduced row echelon form of A and R is the product of every
// row operation applied so far (hence invertible). Replacing one row of A
// refreshes the state through a rank-one update, reusing the accumulated R and
// pivot structure instead of eliminating the new matrix from scratch.
//
// Two update paths are provided:
//
//   - When A is square and full rank, E is the identity and R = A^-1. The
//     Sherman-Morrison formula restores R' = (A')^-1 in O(n^2) field work;
//     this is the path the scale fixture exercises. If the replacement makes A
//     singular, the formula's denominator vanishes and the state falls back to
//     the general repair.
//   - Every other shape (rectangular, rank-deficient, or a post-update
//     singular matrix) uses the rank-one refresh E += u*d^T followed by a
//     Gauss-Jordan repair that rides the existing transform.
type ElimState struct {
	F      Field
	A      Matrix
	R      Matrix
	E      Matrix
	Pivots []int
	Ops    ElimOps
}

// NewElimState builds the initial state from A.
func NewElimState(a Matrix) ElimState {
	e, r, pivots := rrefWithTransform(a, true)
	return ElimState{
		F:      a.F,
		A:      a.Clone(),
		R:      r,
		E:      e,
		Pivots: pivots,
	}
}

// CheckInvariant re-derives R*A and confirms it equals E and that E really is
// in reduced row echelon form with the recorded pivots. Test code calls it
// after mutating steps; hot benchmark paths deliberately avoid it.
func (s ElimState) CheckInvariant() error {
	ra, err := MatMul(s.R, s.A)
	if err != nil {
		return err
	}
	if !ra.Equal(s.E) {
		return fmt.Errorf("R*A != E after elimination step")
	}
	_, pivots, rank := RREF(s.A)
	if rank != len(s.Pivots) {
		return fmt.Errorf("rank drift: state has %d pivots, fresh RREF has %d", len(s.Pivots), rank)
	}
	for i, p := range pivots {
		if s.Pivots[i] != p {
			return fmt.Errorf("pivot drift: state has %v, fresh RREF has %v", s.Pivots, pivots)
		}
	}
	return nil
}

// MatMul returns a*b over the shared field.
func MatMul(a, b Matrix) (Matrix, error) {
	if a.F.P != b.F.P {
		return Matrix{}, fmt.Errorf("matmul over different fields GF(%d)/GF(%d)", a.F.P, b.F.P)
	}
	if a.ColsCount() != b.RowsCount() {
		return Matrix{}, fmt.Errorf("matmul shape mismatch: (%d,%d) * (%d,%d)",
			a.RowsCount(), a.ColsCount(), b.RowsCount(), b.ColsCount())
	}
	out := make([][]int, a.RowsCount())
	for i := 0; i < a.RowsCount(); i++ {
		row := make([]int, b.ColsCount())
		for k := 0; k < a.ColsCount(); k++ {
			if a.Rows[i][k] == 0 {
				continue
			}
			aik := a.Rows[i][k]
			for j := 0; j < b.ColsCount(); j++ {
				row[j] = a.F.Add(row[j], a.F.Mul(aik, b.Rows[k][j]))
			}
		}
		out[i] = row
	}
	return Matrix{F: a.F, Rows: out}, nil
}

// ReplaceRow updates A by overwriting row k with newRow and reuses the
// accumulated state. Algebra:
//
//	A' = A + e_k * d^T,  d = newRow - oldRow
//	R * A' = R*A + (R*e_k) * d^T = E + u * d^T   (u = column k of R)
//
// so R stays a valid left transform; only E needs the rank-one refresh and a
// repair back to RREF.
func (s ElimState) ReplaceRow(k int, newRow []int) (ElimState, error) {
	if k < 0 || k >= s.A.RowsCount() {
		return ElimState{}, fmt.Errorf("row %d out of range [0,%d)", k, s.A.RowsCount())
	}
	if len(newRow) != s.A.ColsCount() {
		return ElimState{}, fmt.Errorf("new row has %d entries, want %d", len(newRow), s.A.ColsCount())
	}
	next := ElimState{F: s.F, A: s.A.Clone(), R: s.R.Clone(), E: s.E.Clone(), Ops: s.Ops}
	for j, v := range newRow {
		if v < 0 || v >= s.F.P {
			return ElimState{}, fmt.Errorf("new row entry %d outside GF(%d)", v, s.F.P)
		}
		next.A.Rows[k][j] = v
	}
	d := make([]int, s.A.ColsCount())
	for j := range d {
		d[j] = s.F.Sub(newRow[j], s.A.Rows[k][j])
	}
	u := s.R.Col(k) // u = R * e_k

	// Fast path: square full-rank state, R = A^-1 and E = I.
	if s.A.RowsCount() == s.A.ColsCount() && len(s.Pivots) == s.A.RowsCount() {
		if done, err := s.shermanMorrison(&next, u, d); err != nil {
			return ElimState{}, err
		} else if done {
			return next, nil
		}
	}

	// General path: rank-one refresh E += u * d^T ...
	for i, ui := range u {
		if ui == 0 {
			continue // row i of E is provably untouched
		}
		for j, dj := range d {
			if dj == 0 {
				continue
			}
			next.E.Rows[i][j] = s.F.Add(next.E.Rows[i][j], s.F.Mul(ui, dj))
			next.Ops.RankOneFMA++
		}
	}
	// ... then repair back to RREF while mirroring the row operations onto R
	// so the R*A = E invariant survives. The invariant itself is verified by
	// the tests (CheckInvariant), not on the hot update path.
	var ops ElimOps
	next.Pivots, ops = gaussJordanCounted(&next.E, &next.R)
	next.Ops = addOps(next.Ops, ops)
	next.Ops.Fallbacks++
	return next, nil
}

// shermanMorrison applies the rank-one inverse update
//
//	(A + e_k d^T)^-1 = R - u (d^T R) / (1 + d^T u),  u = R e_k
//
// in O(n^2) field work. It reports done=false when the denominator is zero,
// i.e. the replacement makes the matrix singular and the general repair must
// take over.
func (s ElimState) shermanMorrison(next *ElimState, u, d []int) (bool, error) {
	n := s.A.RowsCount()
	// w^T = d^T R, computed as w_j = sum_i d_i R[i][j].
	w := make([]int, n)
	for j := 0; j < n; j++ {
		acc := 0
		for i := 0; i < n; i++ {
			if d[i] == 0 || s.R.Rows[i][j] == 0 {
				continue
			}
			acc = s.F.Add(acc, s.F.Mul(d[i], s.R.Rows[i][j]))
			next.Ops.MatVecFMA++
		}
		w[j] = acc
	}
	// delta = 1 + d^T u.
	delta := 1
	for i := range d {
		if d[i] == 0 || u[i] == 0 {
			continue
		}
		delta = s.F.Add(delta, s.F.Mul(d[i], u[i]))
		next.Ops.DotFMA++
	}
	if delta == 0 {
		return false, nil // A' is singular
	}
	invDelta := s.F.Inv(delta)
	for i := 0; i < n; i++ {
		if u[i] == 0 {
			continue
		}
		for j := 0; j < n; j++ {
			if w[j] == 0 {
				continue
			}
			// R'[i][j] = R[i][j] - invDelta * u[i] * w[j]
			corr := s.F.Mul(invDelta, s.F.Mul(u[i], w[j]))
			next.R.Rows[i][j] = s.F.Sub(next.R.Rows[i][j], corr)
			next.Ops.RankOneFMA++
		}
	}
	// R' A' = I, so the RREF of the updated full-rank matrix is the identity.
	next.E = Identity(s.F, n)
	next.Pivots = rangeIndices(n)
	next.Ops.SMUpdates++
	return true, nil
}

// FullRebuild eliminates the current A from scratch with the same operation
// accounting, serving as the reference path in benchmarks and scale runs.
func FullRebuild(a Matrix) (ElimState, ElimOps) {
	e := a.Clone()
	r := Identity(a.F, a.RowsCount())
	pivots, ops := gaussJordanCounted(&e, &r)
	return ElimState{F: a.F, A: a.Clone(), R: r, E: e, Pivots: pivots, Ops: ops}, ops
}

func addOps(a, b ElimOps) ElimOps {
	return ElimOps{
		RankOneFMA: a.RankOneFMA + b.RankOneFMA,
		MatVecFMA:  a.MatVecFMA + b.MatVecFMA,
		DotFMA:     a.DotFMA + b.DotFMA,
		RowSwaps:   a.RowSwaps + b.RowSwaps,
		RowScales:  a.RowScales + b.RowScales,
		RowAdds:    a.RowAdds + b.RowAdds,
		RowAddFMA:  a.RowAddFMA + b.RowAddFMA,
		SMUpdates:  a.SMUpdates + b.SMUpdates,
		Fallbacks:  a.Fallbacks + b.Fallbacks,
	}
}

// diffOps returns the per-step operation delta b-a (counters are monotone).
func diffOps(b, a ElimOps) ElimOps {
	return ElimOps{
		RankOneFMA: b.RankOneFMA - a.RankOneFMA,
		MatVecFMA:  b.MatVecFMA - a.MatVecFMA,
		DotFMA:     b.DotFMA - a.DotFMA,
		RowSwaps:   b.RowSwaps - a.RowSwaps,
		RowScales:  b.RowScales - a.RowScales,
		RowAdds:    b.RowAdds - a.RowAdds,
		RowAddFMA:  b.RowAddFMA - a.RowAddFMA,
		SMUpdates:  b.SMUpdates - a.SMUpdates,
		Fallbacks:  b.Fallbacks - a.Fallbacks,
	}
}

// gaussJordanCounted performs an in-place Gauss-Jordan reduction on e while
// mirroring the exact row operations onto r, counting field work as it goes.
func gaussJordanCounted(e, r *Matrix) ([]int, ElimOps) {
	var ops ElimOps
	pivots := make([]int, 0)
	row := 0
	for col := 0; col < e.ColsCount() && row < e.RowsCount(); col++ {
		pivot := -1
		for i := row; i < e.RowsCount(); i++ {
			if e.Rows[i][col] != 0 {
				pivot = i
				break
			}
		}
		if pivot < 0 {
			continue
		}
		if pivot != row {
			e.swapRows(row, pivot)
			r.swapRows(row, pivot)
			ops.RowSwaps++
		}
		inv := e.F.Inv(e.Rows[row][col])
		e.scaleRow(row, inv)
		r.scaleRow(row, inv)
		ops.RowScales++
		for i := 0; i < e.RowsCount(); i++ {
			if i == row || e.Rows[i][col] == 0 {
				continue
			}
			factor := e.F.Neg(e.Rows[i][col])
			e.addScaledRow(i, row, factor)
			r.addScaledRow(i, row, factor)
			ops.RowAdds++
			ops.RowAddFMA += e.ColsCount()
		}
		pivots = append(pivots, col)
		row++
	}
	return pivots, ops
}

// TouchedRows reports how many rows of E the rank-one update actually
// modifies: rows i with (R*e_k)_i != 0. A small number is where incremental
// reuse wins over a full rebuild on the general path.
func (s ElimState) TouchedRows(k int) int {
	u := s.R.Col(k)
	n := 0
	for _, ui := range u {
		if ui != 0 {
			n++
		}
	}
	return n
}
