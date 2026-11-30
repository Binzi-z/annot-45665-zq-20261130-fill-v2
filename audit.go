package fixture

import (
	"fmt"
	"math/big"
	"sort"
	"strings"
)

// RelationCertificate is an independently checkable proof that a minimal
// subset of retained observations is linearly dependent. A verifier only needs
// field arithmetic (no elimination library): it re-substitutes every
// coefficient into the published rows named by the certificate.
type RelationCertificate struct {
	Field        int           `json:"field"`
	Kind         string        `json:"kind"` // always "linear_dependence"
	Observation  []Observation `json:"observations"`
	RowIndices   []int         `json:"row_indices"`
	Coefficients []int         `json:"coefficients"`
	// RelationCheck is the zero vector obtained from sum c_i * row_i, written
	// out entry by entry so a human can audit the arithmetic.
	RelationCheck []int `json:"relation_check"`
	// TouchedPrivateCols are the private coordinates whose equations appear in
	// the dependence: a private column is listed when at least one circuit row
	// carries a non-zero entry there.
	TouchedPrivateCols []int `json:"touched_private_cols"`
	Minimal            bool  `json:"minimal"`
}

// RankCertificate is an independently checkable proof that a minimal subset of
// retained observations determines (all of) the private coordinates. The
// private block of the named rows has full column rank; a verifier re-derives
// the rank and the inclusion-minimality straight from the scenario.
type RankCertificate struct {
	Field              int           `json:"field"`
	Kind               string        `json:"kind"` // always "determining_group"
	Observation        []Observation `json:"observations"`
	RowIndices         []int         `json:"row_indices"`
	PrivateSubmatrix   [][]int       `json:"private_submatrix"`
	PrivateRREF        [][]int       `json:"private_rref"`
	Rank               int           `json:"rank"`
	PrivateCount       int           `json:"private_count"`
	DeterminedPrivCols []int         `json:"determined_private_cols"`
	Minimal            bool          `json:"minimal"`
}

// AuditReport summarises the joint-projection audit for one retained set.
//
// Two distinct witnesses are reported:
//
//   - Leak / FreePrivateDim describe the fibre of each published output. A
//     fibre smaller than GF(P)^#private means the joint projection constrains
//     hidden coordinates; DeterminedPrivCols names coordinates that are fully
//     pinned.
//   - RankCertificates name the smallest observation groups that determine the
//     private block (full private-column rank); RelationCertificates name the
//     smallest linearly dependent observation groups. A form can leak with
//     only the first kind (independent rows that jointly span the private
//     columns) or with both (redundant retained rows).
type AuditReport struct {
	Field                int                   `json:"field"`
	Observations         []Observation         `json:"observations"`
	Width                int                   `json:"width"`
	PrivateCols          []int                 `json:"private_cols"`
	JointRank            int                   `json:"joint_rank"`
	PrivateBlockRank     int                   `json:"private_block_rank"`
	Leak                 bool                  `json:"leak"`
	FreePrivateDim       int                   `json:"free_private_dimension"`
	FibreSize            string                `json:"fibre_size_per_output"`
	DeterminedPrivCols   []int                 `json:"determined_private_cols"`
	MinDeterminingSize   int                   `json:"min_determining_group_size"`
	RankCertificates     []RankCertificate     `json:"rank_certificates"`
	MinCircuitSize       int                   `json:"min_circuit_size"`
	RelationCertificates []RelationCertificate `json:"relation_certificates"`
}

// Audit runs the linear-algebra audit for the scenario's currently retained
// observations. The fixed public values do not enter the decision: fixing
// public coordinates only translates the observation affine space, so the
// freedom of the private block is a property of the joint matrix alone.
func Audit(s Scenario) (AuditReport, error) {
	if err := s.Validate(); err != nil {
		return AuditReport{}, err
	}
	f := Field{P: s.Field}
	joint, attached, err := s.jointRows()
	if err != nil {
		return AuditReport{}, err
	}
	report := AuditReport{
		Field:                f.P,
		Observations:         attached,
		Width:                joint.ColsCount(),
		PrivateCols:          append([]int(nil), s.PrivateCols...),
		RankCertificates:     []RankCertificate{},
		RelationCertificates: []RelationCertificate{},
		DeterminedPrivCols:   []int{},
	}
	if joint.RowsCount() == 0 {
		// Nothing retained: every private assignment stays possible.
		report.FibreSize = new(big.Int).Exp(big.NewInt(int64(f.P)), big.NewInt(int64(len(s.PrivateCols))), nil).String()
		report.FreePrivateDim = len(s.PrivateCols)
		return report, nil
	}
	report.JointRank = Rank(joint)
	privBlock := joint.SubMatrix(rangeIndices(joint.RowsCount()), s.PrivateCols)
	report.PrivateBlockRank = Rank(privBlock)
	report.FreePrivateDim = len(s.PrivateCols) - report.PrivateBlockRank
	report.FibreSize = new(big.Int).Exp(big.NewInt(int64(f.P)), big.NewInt(int64(report.FreePrivateDim)), nil).String()
	report.Leak = report.FreePrivateDim < len(s.PrivateCols)

	// A private column is fixed inside every fibre exactly when deleting it
	// strictly lowers the private-block rank (the column is not in the span of
	// the remaining private columns).
	for k, col := range s.PrivateCols {
		others := make([]int, 0, len(s.PrivateCols)-1)
		others = append(others, s.PrivateCols[:k]...)
		others = append(others, s.PrivateCols[k+1:]...)
		if len(others) == 0 {
			if report.PrivateBlockRank > 0 {
				report.DeterminedPrivCols = append(report.DeterminedPrivCols, col)
			}
			continue
		}
		reduced := joint.SubMatrix(rangeIndices(joint.RowsCount()), others)
		if Rank(reduced) < report.PrivateBlockRank {
			report.DeterminedPrivCols = append(report.DeterminedPrivCols, col)
		}
	}

	// Witness kind 1: smallest inclusion-minimal groups whose private block
	// reaches full column rank, i.e. that determine every private coordinate.
	if report.PrivateBlockRank == len(s.PrivateCols) {
		groups := minDeterminingGroups(joint, attached, s.PrivateCols)
		if len(groups) > 0 {
			report.MinDeterminingSize = len(groups[0].RowIndices)
			report.RankCertificates = groups
		}
	}

	// Witness kind 2: matroid circuits of the joint rows (linear dependence).
	circuits := MinCircuits(joint, 24)
	if len(circuits) > 0 {
		report.MinCircuitSize = len(circuits[0])
		for _, idx := range circuits {
			if len(idx) != report.MinCircuitSize {
				break // circuits are returned shortest first
			}
			cert, err := buildRelationCertificate(f, joint, attached, idx, s.PrivateCols)
			if err != nil {
				return AuditReport{}, err
			}
			report.RelationCertificates = append(report.RelationCertificates, cert)
		}
	}
	return report, nil
}

// minDeterminingGroups enumerates inclusion-minimal row subsets whose private
// block has full column rank, returning the shortest ones. Enumeration is
// bounded because the audit targets small forms.
func minDeterminingGroups(joint Matrix, attached []Observation, privateCols []int) []RankCertificate {
	n := joint.RowsCount()
	k := len(privateCols)
	seen := map[string]bool{}
	var best [][]int
	bestSize := n + 1
	privateRankOf := func(idxs []int) int {
		if len(idxs) == 0 {
			return 0
		}
		return Rank(joint.SubMatrix(idxs, privateCols))
	}
	var dfs func(next int, chosen []int)
	dfs = func(next int, chosen []int) {
		if len(chosen) >= bestSize {
			return // cannot improve on the best size already found
		}
		for e := next; e < n; e++ {
			candidate := append(append([]int(nil), chosen...), e)
			if privateRankOf(candidate) == k {
				// Inclusion-minimal: every strict prefix subset here is
				// independent-ranked below k by construction of the DFS, but
				// verify deletion of each member explicitly for safety.
				minimal := true
				for skip := range candidate {
					rest := append(append([]int(nil), candidate[:skip]...), candidate[skip+1:]...)
					if privateRankOf(rest) == k {
						minimal = false
						break
					}
				}
				if minimal {
					key := indexKey(candidate)
					if !seen[key] {
						seen[key] = true
						best = append(best, candidate)
						if len(candidate) < bestSize {
							bestSize = len(candidate)
						}
					}
				}
				continue // extending a full-rank set cannot stay minimal
			}
			dfs(e+1, candidate)
		}
	}
	dfs(0, nil)
	sort.Slice(best, func(i, j int) bool { return indexKey(best[i]) < indexKey(best[j]) })
	var out []RankCertificate
	for _, idx := range best {
		if len(idx) != bestSize {
			continue
		}
		sub := joint.SubMatrix(idx, privateCols)
		rref, _, rank := RREF(sub)
		obs := make([]Observation, len(idx))
		for t, ri := range idx {
			obs[t] = attached[ri]
		}
		out = append(out, RankCertificate{
			Field:              joint.F.P,
			Kind:               "determining_group",
			Observation:        obs,
			RowIndices:         append([]int(nil), idx...),
			PrivateSubmatrix:   cloneRows(sub.Rows),
			PrivateRREF:        cloneRows(rref.Rows),
			Rank:               rank,
			PrivateCount:       k,
			DeterminedPrivCols: append([]int(nil), privateCols...),
			Minimal:            true,
		})
	}
	return out
}

func cloneRows(rows [][]int) [][]int {
	out := make([][]int, len(rows))
	for i, r := range rows {
		out[i] = append([]int(nil), r...)
	}
	return out
}

// MinCircuits enumerates the circuits (minimal dependent row subsets) of m,
// shortest first. A row matroid circuit is the smallest possible group of
// observations that can mutually constrain a hidden value through redundancy.
// The exhaustive search is intentionally bounded: audits target small forms.
func MinCircuits(m Matrix, maxRows int) [][]int {
	n := m.RowsCount()
	if n == 0 || n > maxRows {
		return nil
	}
	seen := make(map[string]bool)
	var circuits [][]int

	independenceRank := func(idxs []int) int {
		if len(idxs) == 0 {
			return 0
		}
		return Rank(m.SubMatrix(idxs, rangeIndices(m.ColsCount())))
	}

	// DFS over independent prefixes. Whenever extending an independent subset S
	// with row e makes it dependent, S+e is itself a circuit (the unique
	// dependence created by adding one vector to an independent set).
	var dfs func(next int, chosen []int)
	dfs = func(next int, chosen []int) {
		for e := next; e < n; e++ {
			candidate := append(append([]int(nil), chosen...), e)
			if independenceRank(candidate) < len(candidate) {
				key := indexKey(candidate)
				if !seen[key] {
					seen[key] = true
					circuits = append(circuits, candidate)
				}
				continue // do not extend dependent prefixes
			}
			dfs(e+1, candidate)
		}
	}
	dfs(0, nil)
	sort.Slice(circuits, func(i, j int) bool {
		if len(circuits[i]) != len(circuits[j]) {
			return len(circuits[i]) < len(circuits[j])
		}
		return indexKey(circuits[i]) < indexKey(circuits[j])
	})
	return circuits
}

func indexKey(idxs []int) string {
	parts := make([]string, len(idxs))
	for i, v := range idxs {
		parts[i] = fmt.Sprintf("%d", v)
	}
	return strings.Join(parts, ",")
}

// buildRelationCertificate turns a circuit into a portable relation.
// Coefficients are recovered by solving headMat^T * u = -lastRow over the
// field: the circuit's first k-1 rows are independent, so the last row is
// their unique linear combination.
func buildRelationCertificate(f Field, joint Matrix, attached []Observation, idx []int, privateCols []int) (RelationCertificate, error) {
	k := len(idx)
	lastRow := joint.Row(idx[k-1])
	coeff := make([]int, k)
	if k == 1 {
		// Singleton circuit: the row must itself be the zero row, so the
		// canonical relation is 1 * row = 0 with no system to solve.
		if !joint.F.IsZeroVector(lastRow) {
			return RelationCertificate{}, fmt.Errorf("internal: singleton circuit row is not zero")
		}
		coeff[0] = 1
	} else {
		head := idx[:k-1]
		// Coefficient matrix of headMat^T * u = -lastRow: one equation per column.
		coefRows := make([][]int, joint.ColsCount())
		rhs := make([]int, joint.ColsCount())
		for col := 0; col < joint.ColsCount(); col++ {
			row := make([]int, k-1)
			for t, ri := range head {
				row[t] = joint.Rows[ri][col]
			}
			coefRows[col] = row
			rhs[col] = f.Neg(lastRow[col])
		}
		coefMat, err := NewMatrix(f, coefRows)
		if err != nil {
			return RelationCertificate{}, err
		}
		sol, err := SolveLinear(coefMat, rhs)
		if err != nil {
			return RelationCertificate{}, err
		}
		if !sol.Consistent {
			return RelationCertificate{}, fmt.Errorf("internal: circuit relation is inconsistent")
		}
		copy(coeff, sol.Particular)
		coeff[k-1] = 1
	}

	// Normalise so the first non-zero coefficient is 1: gives every verifier
	// the same canonical relation regardless of row ordering.
	first := -1
	for i, c := range coeff {
		if c != 0 {
			first = i
			break
		}
	}
	if first < 0 {
		return RelationCertificate{}, fmt.Errorf("internal: circuit produced the zero relation")
	}
	scale := f.Inv(coeff[first])
	for i := range coeff {
		coeff[i] = f.Mul(coeff[i], scale)
	}

	// Re-substitute: weighted sum of the named rows must be the zero vector.
	check := make([]int, joint.ColsCount())
	for col := 0; col < joint.ColsCount(); col++ {
		acc := 0
		for t, ri := range idx {
			acc = f.Add(acc, f.Mul(coeff[t], joint.Rows[ri][col]))
		}
		check[col] = acc
	}
	if !f.IsZeroVector(check) {
		return RelationCertificate{}, fmt.Errorf("internal: certificate relation does not cancel")
	}
	touched := map[int]bool{}
	for _, pc := range privateCols {
		for _, ri := range idx {
			if joint.Rows[ri][pc] != 0 {
				touched[pc] = true
				break
			}
		}
	}
	touchedCols := make([]int, 0, len(touched))
	for c := range touched {
		touchedCols = append(touchedCols, c)
	}
	sort.Ints(touchedCols)
	obs := make([]Observation, k)
	for t, ri := range idx {
		obs[t] = attached[ri]
	}
	return RelationCertificate{
		Field:              f.P,
		Kind:               "linear_dependence",
		Observation:        obs,
		RowIndices:         append([]int(nil), idx...),
		Coefficients:       coeff,
		RelationCheck:      check,
		TouchedPrivateCols: touchedCols,
		Minimal:            true,
	}, nil
}

// VerifyRankCertificate re-derives every claim in cert straight from the
// scenario using only rank oracle calls on the named private blocks.
func VerifyRankCertificate(s Scenario, cert RankCertificate) error {
	if err := s.Validate(); err != nil {
		return err
	}
	f := Field{P: s.Field}
	if cert.Field != f.P {
		return fmt.Errorf("certificate is over GF(%d), scenario over GF(%d)", cert.Field, f.P)
	}
	k := len(cert.RowIndices)
	if k == 0 {
		return fmt.Errorf("determining group is empty")
	}
	if len(cert.Observation) != k {
		return fmt.Errorf("certificate arrays have mismatched lengths")
	}
	joint, attached, err := s.jointRows()
	if err != nil {
		return err
	}
	uniq := map[int]bool{}
	for t, ri := range cert.RowIndices {
		if ri < 0 || ri >= joint.RowsCount() {
			return fmt.Errorf("row index %d out of range [0,%d)", ri, joint.RowsCount())
		}
		if uniq[ri] {
			return fmt.Errorf("row index %d appears twice", ri)
		}
		uniq[ri] = true
		if attached[ri] != cert.Observation[t] {
			return fmt.Errorf("observation metadata at position %d does not match the scenario", t)
		}
	}
	sub := joint.SubMatrix(cert.RowIndices, s.PrivateCols)
	gotRank := Rank(sub)
	if gotRank != cert.Rank {
		return fmt.Errorf("rank claim %d does not reproduce (got %d)", cert.Rank, gotRank)
	}
	if gotRank != len(s.PrivateCols) {
		return fmt.Errorf("group rank %d does not cover all %d private columns", gotRank, len(s.PrivateCols))
	}
	if cert.PrivateCount != len(s.PrivateCols) {
		return fmt.Errorf("private count claim mismatch")
	}
	// Minimality: deleting any row must lower the private-block rank.
	for skip := range cert.RowIndices {
		rest := make([]int, 0, k-1)
		for t, ri := range cert.RowIndices {
			if t != skip {
				rest = append(rest, ri)
			}
		}
		if Rank(joint.SubMatrix(rest, s.PrivateCols)) >= gotRank {
			return fmt.Errorf("not minimal: deleting position %d keeps full rank", skip)
		}
	}
	if !cert.Minimal {
		return fmt.Errorf("certificate is not marked minimal")
	}
	if !sameIntSet(cert.DeterminedPrivCols, s.PrivateCols) {
		return fmt.Errorf("determined-column claim does not match the private partition")
	}
	return nil
}

// VerifyRelationCertificate re-derives every claim in cert straight from the
// scenario. It is the in-process twin of scripts/verify_cert.py.
func VerifyRelationCertificate(s Scenario, cert RelationCertificate) error {
	if err := s.Validate(); err != nil {
		return err
	}
	f := Field{P: s.Field}
	if cert.Field != f.P {
		return fmt.Errorf("certificate is over GF(%d), scenario over GF(%d)", cert.Field, f.P)
	}
	k := len(cert.RowIndices)
	if k < 1 {
		return fmt.Errorf("a circuit needs at least 1 row, got %d", k)
	}
	if len(cert.Coefficients) != k || len(cert.Observation) != k {
		return fmt.Errorf("certificate arrays have mismatched lengths")
	}
	joint, attached, err := s.jointRows()
	if err != nil {
		return err
	}
	uniq := map[int]bool{}
	allZero := true
	for t, ri := range cert.RowIndices {
		if ri < 0 || ri >= joint.RowsCount() {
			return fmt.Errorf("row index %d out of range [0,%d)", ri, joint.RowsCount())
		}
		if uniq[ri] {
			return fmt.Errorf("row index %d appears twice", ri)
		}
		uniq[ri] = true
		c := cert.Coefficients[t]
		if c < 0 || c >= f.P {
			return fmt.Errorf("coefficient %d outside GF(%d)", c, f.P)
		}
		if c != 0 {
			allZero = false
		}
		if attached[ri] != cert.Observation[t] {
			return fmt.Errorf("observation metadata at position %d does not match the scenario", t)
		}
	}
	if allZero {
		return fmt.Errorf("coefficients are all zero")
	}
	// 1. Relation substitution over every column.
	for col := 0; col < joint.ColsCount(); col++ {
		acc := 0
		for t, ri := range cert.RowIndices {
			acc = f.Add(acc, f.Mul(cert.Coefficients[t], joint.Rows[ri][col]))
		}
		if acc != 0 {
			return fmt.Errorf("relation fails at column %d: got %d, want 0", col, acc)
		}
		if col < len(cert.RelationCheck) && cert.RelationCheck[col] != 0 {
			return fmt.Errorf("relation_check at column %d is not zero", col)
		}
	}
	// 2. Minimality: deleting any one row restores independence. For a
	// singleton circuit (a zero row) this is vacuous.
	for skip := range cert.RowIndices {
		rest := make([]int, 0, k-1)
		for t, ri := range cert.RowIndices {
			if t != skip {
				rest = append(rest, ri)
			}
		}
		if len(rest) > 0 && Rank(joint.SubMatrix(rest, rangeIndices(joint.ColsCount()))) != len(rest) {
			return fmt.Errorf("not minimal: rows without position %d are still dependent", skip)
		}
	}
	if !cert.Minimal {
		return fmt.Errorf("certificate is not marked minimal")
	}
	// 3. Touched-private-column claim.
	want := map[int]bool{}
	for _, pc := range s.PrivateCols {
		for _, ri := range cert.RowIndices {
			if joint.Rows[ri][pc] != 0 {
				want[pc] = true
				break
			}
		}
	}
	if len(want) != len(cert.TouchedPrivateCols) {
		return fmt.Errorf("touched column count mismatch")
	}
	for _, c := range cert.TouchedPrivateCols {
		if !want[c] {
			return fmt.Errorf("column %d is not actually touched", c)
		}
	}
	return nil
}
