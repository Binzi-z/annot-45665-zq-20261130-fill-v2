package fixture

import (
	"strconv"
)

// RREF returns the reduced row echelon form of m together with the pivot
// column indices (in increasing order) and the rank.
func RREF(m Matrix) (Matrix, []int, int) {
	e, _, pivots := rrefWithTransform(m, false)
	return e, pivots, len(pivots)
}

// RREFWithTransform returns the RREF E of m and the invertible square matrix R
// such that R*m = E. R records the full sequence of Gauss-Jordan row
// operations; it is the seed state reused by the incremental eliminator.
func RREFWithTransform(m Matrix) (e Matrix, r Matrix, pivots []int) {
	return rrefWithTransform(m, true)
}

func rrefWithTransform(m Matrix, withTransform bool) (Matrix, Matrix, []int) {
	e := m.Clone()
	var r Matrix
	if withTransform {
		r = Identity(m.F, m.RowsCount())
	}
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
		e.swapRows(row, pivot)
		if withTransform {
			r.swapRows(row, pivot)
		}
		// Scale the pivot row so the leading entry is 1.
		inv := e.F.Inv(e.Rows[row][col])
		e.scaleRow(row, inv)
		if withTransform {
			r.scaleRow(row, inv)
		}
		// Eliminate the pivot column in every other row (Gauss-Jordan).
		for i := 0; i < e.RowsCount(); i++ {
			if i == row || e.Rows[i][col] == 0 {
				continue
			}
			factor := e.F.Neg(e.Rows[i][col])
			e.addScaledRow(i, row, factor)
			if withTransform {
				r.addScaledRow(i, row, factor)
			}
		}
		pivots = append(pivots, col)
		row++
	}
	return e, r, pivots
}

func (m Matrix) swapRows(i, j int) {
	m.Rows[i], m.Rows[j] = m.Rows[j], m.Rows[i]
}

func (m Matrix) scaleRow(i int, factor int) {
	for k := range m.Rows[i] {
		m.Rows[i][k] = m.F.Mul(m.Rows[i][k], factor)
	}
}

// row[i] += factor * row[j]
func (m Matrix) addScaledRow(i, j int, factor int) {
	for k := range m.Rows[i] {
		m.Rows[i][k] = m.F.Add(m.Rows[i][k], m.F.Mul(factor, m.Rows[j][k]))
	}
}

// Rank returns the row rank of m.
func Rank(m Matrix) int {
	_, _, rank := RREF(m)
	return rank
}

// Solve returns the affine solution set of M*x = b as a particular solution
// plus a basis of the null space of M. ok is false when the system is
// inconsistent. All vectors live over M's field.
type LinearSolution struct {
	Particular []int
	NullBasis  [][]int
	Consistent bool
}

// SolveLinear solves M*x = b using Gauss-Jordan on the augmented matrix.
func SolveLinear(m Matrix, b []int) (LinearSolution, error) {
	if len(b) != m.RowsCount() {
		return LinearSolution{}, errDimension("right-hand side", len(b), m.RowsCount())
	}
	aug, err := m.Augment(Matrix{F: m.F, Rows: [][]int{append([]int(nil), b...)}}.transposed())
	if err != nil {
		return LinearSolution{}, err
	}
	e, pivots, _ := RREF(aug)
	n := m.ColsCount()
	// Inconsistency: a zero coefficient row whose augmented entry is non-zero.
	for _, row := range e.Rows {
		allZero := true
		for j := 0; j < n; j++ {
			if row[j] != 0 {
				allZero = false
				break
			}
		}
		if allZero && row[n] != 0 {
			return LinearSolution{Consistent: false}, nil
		}
	}
	// Build a particular solution: free columns default to 0.
	particular := make([]int, n)
	pivotSet := make(map[int]bool, len(pivots))
	for _, p := range pivots {
		pivotSet[p] = true
		// Find the unique row whose pivot is column p.
		for _, row := range e.Rows {
			if row[p] == 1 {
				particular[p] = row[n]
				break
			}
		}
	}
	// Null-space basis: one vector per free column.
	var nullBasis [][]int
	for col := 0; col < n; col++ {
		if pivotSet[col] {
			continue
		}
		v := make([]int, n)
		v[col] = 1
		for _, p := range pivots {
			for _, row := range e.Rows {
				if row[p] == 1 {
					v[p] = m.F.Neg(row[col])
					break
				}
			}
		}
		nullBasis = append(nullBasis, v)
	}
	return LinearSolution{Particular: particular, NullBasis: nullBasis, Consistent: true}, nil
}

func (m Matrix) transposed() Matrix {
	if m.RowsCount() == 0 {
		return Matrix{F: m.F, Rows: [][]int{}}
	}
	rows := make([][]int, m.ColsCount())
	for j := 0; j < m.ColsCount(); j++ {
		row := make([]int, m.RowsCount())
		for i := 0; i < m.RowsCount(); i++ {
			row[i] = m.Rows[i][j]
		}
		rows[j] = row
	}
	return Matrix{F: m.F, Rows: rows}
}

type dimensionError struct{ msg string }

func (e dimensionError) Error() string { return e.msg }

func errDimension(what string, got, want int) error {
	return dimensionError{msg: what + ": got " + strconv.Itoa(got) + " values, want " + strconv.Itoa(want)}
}
