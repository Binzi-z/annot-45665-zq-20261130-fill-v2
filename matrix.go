package fixture

import (
	"fmt"
)

// Matrix is a dense row-major matrix over a fixed prime field.
type Matrix struct {
	F    Field
	Rows [][]int // every entry is reduced to 0..F.P-1
}

// NewMatrix validates the rectangular shape and field range of data and
// returns an owned matrix (the caller may keep mutating data afterwards).
func NewMatrix(f Field, data [][]int) (Matrix, error) {
	if len(data) == 0 {
		return Matrix{F: f, Rows: [][]int{}}, nil
	}
	cols := len(data[0])
	if cols == 0 {
		return Matrix{}, fmt.Errorf("matrix rows must have at least one column")
	}
	rows := make([][]int, len(data))
	for i, raw := range data {
		if len(raw) != cols {
			return Matrix{}, fmt.Errorf("matrix row %d has %d columns, want %d", i, len(raw), cols)
		}
		row := make([]int, cols)
		for j, v := range raw {
			if v < 0 || v >= f.P {
				return Matrix{}, fmt.Errorf("entry (%d,%d)=%d is outside GF(%d)", i, j, v, f.P)
			}
			row[j] = v
		}
		rows[i] = row
	}
	return Matrix{F: f, Rows: rows}, nil
}

// RowsCount / ColsCount report the matrix dimensions.
func (m Matrix) RowsCount() int { return len(m.Rows) }

// ColsCount reports the common row width; the zero-row matrix has width 0.
func (m Matrix) ColsCount() int {
	if len(m.Rows) == 0 {
		return 0
	}
	return len(m.Rows[0])
}

// Clone returns a deep copy.
func (m Matrix) Clone() Matrix {
	rows := make([][]int, len(m.Rows))
	for i, r := range m.Rows {
		rows[i] = append([]int(nil), r...)
	}
	return Matrix{F: m.F, Rows: rows}
}

// Row returns a copy of row i.
func (m Matrix) Row(i int) []int { return append([]int(nil), m.Rows[i]...) }

// Col returns a copy of column j.
func (m Matrix) Col(j int) []int {
	out := make([]int, m.RowsCount())
	for i := range m.Rows {
		out[i] = m.Rows[i][j]
	}
	return out
}

// SubMatrix keeps the requested rows and columns (indices into the original
// matrix). It is used to split the private and public blocks of the encoding.
func (m Matrix) SubMatrix(rowIdx, colIdx []int) Matrix {
	out := make([][]int, len(rowIdx))
	for i, r := range rowIdx {
		row := make([]int, len(colIdx))
		for j, c := range colIdx {
			row[j] = m.Rows[r][c]
		}
		out[i] = row
	}
	return Matrix{F: m.F, Rows: out}
}

// Augment returns [m | other].
func (m Matrix) Augment(other Matrix) (Matrix, error) {
	if m.F.P != other.F.P {
		return Matrix{}, fmt.Errorf("cannot augment matrices over GF(%d) and GF(%d)", m.F.P, other.F.P)
	}
	if m.RowsCount() != other.RowsCount() {
		return Matrix{}, fmt.Errorf("cannot augment matrices with %d and %d rows", m.RowsCount(), other.RowsCount())
	}
	rows := make([][]int, m.RowsCount())
	for i := range m.Rows {
		row := make([]int, 0, m.ColsCount()+other.ColsCount())
		row = append(row, m.Rows[i]...)
		row = append(row, other.Rows[i]...)
		rows[i] = row
	}
	return Matrix{F: m.F, Rows: rows}, nil
}

// Dot returns the inner product of two field vectors.
func (f Field) Dot(a, b []int) (int, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("dot of vectors with lengths %d and %d", len(a), len(b))
	}
	acc := 0
	for i := range a {
		acc = f.Add(acc, f.Mul(a[i], b[i]))
	}
	return acc, nil
}

// MulVec returns M*v.
func (m Matrix) MulVec(v []int) ([]int, error) {
	if len(v) != m.ColsCount() {
		return nil, fmt.Errorf("matrix has %d columns but vector has %d entries", m.ColsCount(), len(v))
	}
	out := make([]int, m.RowsCount())
	for i, row := range m.Rows {
		sum, err := m.F.Dot(row, v)
		if err != nil {
			return nil, err
		}
		out[i] = sum
	}
	return out, nil
}

// Equal reports whether two matrices are entry-wise identical.
func (m Matrix) Equal(other Matrix) bool {
	if m.F.P != other.F.P || m.RowsCount() != other.RowsCount() || m.ColsCount() != other.ColsCount() {
		return false
	}
	for i := range m.Rows {
		for j := range m.Rows[i] {
			if m.Rows[i][j] != other.Rows[i][j] {
				return false
			}
		}
	}
	return true
}

// IsZeroVector reports whether v is the all-zero vector over the field.
func (f Field) IsZeroVector(v []int) bool {
	for _, x := range v {
		if f.Mod(x) != 0 {
			return false
		}
	}
	return true
}

// Identity returns the n-by-n identity matrix over f.
func Identity(f Field, n int) Matrix {
	rows := make([][]int, n)
	for i := 0; i < n; i++ {
		row := make([]int, n)
		row[i] = 1
		rows[i] = row
	}
	return Matrix{F: f, Rows: rows}
}

// rangeIndices returns [0, n).
func rangeIndices(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}
