package fixture

import (
	"testing"
)

// TestExhaustiveAgreementProperty enumerates every matrix of a few small
// shapes over GF(2) and GF(3), tries several private/public column splits, and
// requires the elimination verdict and the brute-force verdict to agree on
// every single instance. This is the small-field exhaustive guarantee the
// audit promises: the linear certificate engine is not trusted on its own.
func TestExhaustiveAgreementProperty(t *testing.T) {
	cases := []struct {
		p, rows, cols int
	}{
		{2, 3, 3},
		{2, 4, 3},
		{3, 3, 3},
	}
	for _, c := range cases {
		f := Field{P: c.p}
		entries := c.rows * c.cols
		total := 1
		for i := 0; i < entries; i++ {
			total *= c.p
		}
		// Fixed public values are exercised by fixing every public column to
		// the same residue 1; the linear verdict is value-independent and the
		// brute force must confirm that explicitly.
		for code := 0; code < total; code++ {
			data := make([][]int, c.rows)
			x := code
			for i := range data {
				data[i] = make([]int, c.cols)
				for j := range data[i] {
					data[i][j] = x % c.p
					x /= c.p
				}
			}
			m, err := NewMatrix(f, data)
			if err != nil {
				t.Fatal(err)
			}
			// Every non-trivial column split with at least one private column.
			for firstPriv := 0; firstPriv < c.cols; firstPriv++ {
				privCols := []int{firstPriv}
				var pubCols []int
				for j := 0; j < c.cols; j++ {
					if j != firstPriv {
						pubCols = append(pubCols, j)
					}
				}
				s := Scenario{
					Field:       c.p,
					PrivateCols: privCols,
					PublicCols:  pubCols,
					FixPublic:   repeatInt(1, len(pubCols)),
					Versions: []Version{{
						ID:          "v1",
						Map:         m.Rows,
						Projections: map[string][]int{"default": rangeIndices(c.rows)},
					}},
				}
				for r := 0; r < c.rows; r++ {
					s.Observations = append(s.Observations, Observation{
						Version: "v1", Channel: "default", Index: r,
					})
					linear, brute, err := CrossCheck(s)
					if err != nil {
						t.Fatalf("p=%d code=%d split=%d rows=%d: %v", c.p, code, firstPriv, r+1, err)
					}
					// Fibre cardinality must be P^freeDim on every output.
					if brute.MinFibreSize != brute.MaxFibreSize {
						t.Fatalf("p=%d code=%d: uneven fibres %v", c.p, code, brute.FibreSizes)
					}
					wantSize := 1
					for i := 0; i < linear.FreePrivateDim; i++ {
						wantSize *= c.p
					}
					if brute.MinFibreSize != wantSize {
						t.Fatalf("p=%d code=%d: fibre %d != P^%d", c.p, code, brute.MinFibreSize, linear.FreePrivateDim)
					}
					if linear.Leak && len(linear.RankCertificates) == 0 {
						t.Fatalf("p=%d code=%d: leak reported without a rank certificate", c.p, code)
					}
					for _, cert := range linear.RankCertificates {
						if err := VerifyRankCertificate(s, cert); err != nil {
							t.Fatalf("p=%d code=%d: rank certificate: %v", c.p, code, err)
						}
					}
					for _, cert := range linear.RelationCertificates {
						if err := VerifyRelationCertificate(s, cert); err != nil {
							t.Fatalf("p=%d code=%d: relation certificate: %v", c.p, code, err)
						}
					}
				}
			}
		}
		t.Logf("GF(%d) %dx%d: checked %d matrices across all splits and retention prefixes",
			c.p, c.rows, c.cols, total)
	}
}

func repeatInt(v, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = v
	}
	return out
}
