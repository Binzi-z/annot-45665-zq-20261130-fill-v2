package fixture

import (
	"testing"
)

func TestFieldArithmetic(t *testing.T) {
	if _, err := NewField(4); err == nil {
		t.Fatal("4 must be rejected as non-prime")
	}
	if _, err := NewField(1); err == nil {
		t.Fatal("1 must be rejected as non-prime")
	}
	for _, p := range []int{2, 3, 5, 7, 11, 13} {
		f := Field{P: p}
		for a := 0; a < p; a++ {
			for b := 0; b < p; b++ {
				sum := f.Add(a, b)
				if f.Sub(sum, b) != a {
					t.Fatalf("GF(%d): add/sub roundtrip failed at %d,%d", p, a, b)
				}
				prod := f.Mul(a, b)
				if a != 0 && f.Div(prod, a) != b {
					t.Fatalf("GF(%d): mul/div roundtrip failed at %d,%d", p, a, b)
				}
			}
			if a != 0 && f.Mul(a, f.Inv(a)) != 1 {
				t.Fatalf("GF(%d): inverse failed at %d", p, a)
			}
		}
	}
	// Negative reduction path used by certificate arithmetic.
	f := Field{P: 5}
	if f.Mod(-7) != 3 {
		t.Fatalf("Mod(-7) = %d, want 3", f.Mod(-7))
	}
}

func TestRREFTransformInvariant(t *testing.T) {
	cases := [][][]int{
		{{1, 1, 0}, {0, 1, 1}},
		// Row 2 = row 0 + row 1 over every prime field: an explicit dependence.
		{{1, 0, 1}, {0, 1, 1}, {1, 1, 0}},
		{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
		{{1, 1}, {1, 1}, {1, 1}},
		{{0, 1, 2}, {1, 0, 3}, {2, 3, 1}},
	}
	for _, p := range []int{2, 3, 5} {
		f := Field{P: p}
		for ci, data := range cases {
			// Skip matrices whose entries do not reduce to this field.
			if !fitsField(data, p) {
				continue
			}
			m, err := NewMatrix(f, data)
			if err != nil {
				t.Fatalf("case %d: %v", ci, err)
			}
			e, r, pivots := RREFWithTransform(m)
			re, err := MatMul(r, m)
			if err != nil {
				t.Fatal(err)
			}
			if !re.Equal(e) {
				t.Fatalf("GF(%d) case %d: R*A != E\nR*A=%v\nE=%v", p, ci, re.Rows, e.Rows)
			}
			e2, pivots2, rank2 := RREF(m)
			if !e.Equal(e2) || len(pivots) != rank2 || !equalIntSlices(pivots, pivots2) {
				t.Fatalf("GF(%d) case %d: transformed RREF disagrees with plain RREF", p, ci)
			}
		}
	}
}

func TestSolveLinear(t *testing.T) {
	f := Field{P: 3}
	m, _ := NewMatrix(f, [][]int{{1, 1, 1}, {2, 1, 2}})
	b := []int{2, 0}
	sol, err := SolveLinear(m, b)
	if err != nil || !sol.Consistent {
		t.Fatalf("expected consistent solution, got err=%v", err)
	}
	// Every solution x = particular + null combinations must satisfy Mx=b.
	for _, base := range [][]int{sol.Particular} {
		x := append([]int(nil), base...)
		y, err := m.MulVec(x)
		if err != nil {
			t.Fatal(err)
		}
		if !equalIntSlices(y, b) {
			t.Fatalf("particular solution gives %v, want %v", y, b)
		}
	}
	for _, nv := range sol.NullBasis {
		y, err := m.MulVec(nv)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range y {
			if v != 0 {
				t.Fatalf("null vector %v maps to %v, want zero", nv, y)
			}
		}
	}
	// Inconsistent system: x = 1, x = 2 over GF(3).
	bad, _ := NewMatrix(f, [][]int{{1}, {1}})
	bsol, err := SolveLinear(bad, []int{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if bsol.Consistent {
		t.Fatal("inconsistent system reported consistent")
	}
}

func equalIntSlices(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func fitsField(data [][]int, p int) bool {
	for _, row := range data {
		for _, v := range row {
			if v < 0 || v >= p {
				return false
			}
		}
	}
	return true
}
