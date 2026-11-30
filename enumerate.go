package fixture

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// FibreWitness is a pair of distinct private assignments that produce the
// identical published output while public coordinates stay fixed. Its
// existence proves the corresponding private coordinate is not determined.
type FibreWitness struct {
	PrivateA []int `json:"private_a"`
	PrivateB []int `json:"private_b"`
	Output   []int `json:"output"`
}

// ExhaustiveReport is the brute-force counterpart of AuditReport, obtained by
// enumerating every private assignment over the (small) field rather than by
// elimination.
type ExhaustiveReport struct {
	Field                 int            `json:"field"`
	PrivateCols           []int          `json:"private_cols"`
	FixedPublic           []int          `json:"fixed_public"`
	TotalAssignments      int            `json:"total_assignments"`
	DistinctOutputs       int            `json:"distinct_outputs"`
	MinFibreSize          int            `json:"min_fibre_size"`
	MaxFibreSize          int            `json:"max_fibre_size"`
	FibreSizes            map[string]int `json:"fibre_sizes"`
	Leak                  bool           `json:"leak"`
	DeterminedPrivateCols []int          `json:"determined_private_cols"`
	AmbiguousPrivateCols  []int          `json:"ambiguous_private_cols"`
	WitnessForAmbiguity   *FibreWitness  `json:"witness_for_ambiguity,omitempty"`
}

type fibreData struct {
	count   int
	colVals []map[int]struct{} // value set per private column inside this fibre
	first   []int              // first private assignment reaching this output
}

// ExhaustiveAudit enumerates all GF(P)^k private assignments with the public
// coordinates fixed (zero when Scenario.FixPublic is empty) and groups them by
// the joint published output. With no leak every output fibre must contain all
// P^k private assignments; a column is determined exactly when its value set
// inside every fibre is a singleton.
func ExhaustiveAudit(s Scenario) (ExhaustiveReport, error) {
	if err := s.Validate(); err != nil {
		return ExhaustiveReport{}, err
	}
	f := Field{P: s.Field}
	joint, _, err := s.jointRows()
	if err != nil {
		return ExhaustiveReport{}, err
	}
	k := len(s.PrivateCols)
	width := 0
	if len(s.Versions) > 0 {
		width = len(s.Versions[0].Map[0])
	}
	fixed := make([]int, width)
	if len(s.FixPublic) > 0 {
		for i, c := range s.PublicCols {
			fixed[c] = s.FixPublic[i]
		}
	}
	report := ExhaustiveReport{
		Field:                 f.P,
		PrivateCols:           append([]int(nil), s.PrivateCols...),
		FibreSizes:            map[string]int{},
		DeterminedPrivateCols: []int{},
		AmbiguousPrivateCols:  []int{},
	}
	pubFixed := make([]int, len(s.PublicCols))
	for i, c := range s.PublicCols {
		pubFixed[i] = fixed[c]
	}
	report.FixedPublic = pubFixed

	if joint.RowsCount() == 0 {
		// No observations: the single fibre is the whole private space.
		total := 1
		for i := 0; i < k; i++ {
			total *= f.P
		}
		report.TotalAssignments = total
		report.DistinctOutputs = 1
		report.MinFibreSize, report.MaxFibreSize = total, total
		report.FibreSizes["()"] = total
		report.AmbiguousPrivateCols = append(report.AmbiguousPrivateCols, s.PrivateCols...)
		return report, nil
	}

	fibres := map[string]*fibreData{}
	total := 0
	z := make([]int, k)
	for {
		x := append([]int(nil), fixed...)
		for i, c := range s.PrivateCols {
			x[c] = z[i]
		}
		y, err := joint.MulVec(x)
		if err != nil {
			return ExhaustiveReport{}, err
		}
		key := vectorKey(y)
		data, ok := fibres[key]
		if !ok {
			data = &fibreData{
				colVals: make([]map[int]struct{}, k),
				first:   append([]int(nil), z...),
			}
			for i := range data.colVals {
				data.colVals[i] = map[int]struct{}{}
			}
			fibres[key] = data
		} else if report.WitnessForAmbiguity == nil {
			report.WitnessForAmbiguity = &FibreWitness{
				PrivateA: append([]int(nil), data.first...),
				PrivateB: append([]int(nil), z...),
				Output:   append([]int(nil), y...),
			}
		}
		data.count++
		for i, v := range z {
			data.colVals[i][v] = struct{}{}
		}
		total++
		if !increment(z, f.P) {
			break
		}
	}

	report.TotalAssignments = total
	report.DistinctOutputs = len(fibres)
	report.MinFibreSize, report.MaxFibreSize = total, 0
	keys := make([]string, 0, len(fibres))
	for key, data := range fibres {
		keys = append(keys, key)
		report.FibreSizes[key] = data.count
		if data.count < report.MinFibreSize {
			report.MinFibreSize = data.count
		}
		if data.count > report.MaxFibreSize {
			report.MaxFibreSize = data.count
		}
	}
	sort.Strings(keys)
	// Reorder FibreSizes deterministically by rebuilding in sorted key order.
	sorted := make(map[string]int, len(report.FibreSizes))
	for _, key := range keys {
		sorted[key] = report.FibreSizes[key]
	}
	report.FibreSizes = sorted
	report.Leak = report.MinFibreSize < total

	for i, col := range s.PrivateCols {
		determined := true
		for _, data := range fibres {
			if len(data.colVals[i]) != 1 {
				determined = false
				break
			}
		}
		if determined {
			report.DeterminedPrivateCols = append(report.DeterminedPrivateCols, col)
		} else {
			report.AmbiguousPrivateCols = append(report.AmbiguousPrivateCols, col)
		}
	}
	return report, nil
}

// increment advances v as a base-p odometer (least significant digit last).
// It returns false once every digit has wrapped, i.e. after the final vector.
func increment(v []int, p int) bool {
	for i := len(v) - 1; i >= 0; i-- {
		v[i]++
		if v[i] < p {
			return true
		}
		v[i] = 0
	}
	return false
}

func vectorKey(v []int) string {
	var b strings.Builder
	b.WriteByte('(')
	for i, x := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(x))
	}
	b.WriteByte(')')
	return b.String()
}

// CrossCheck runs both analyses and asserts the linear-algebra verdict and the
// brute-force verdict agree, returning both reports.
func CrossCheck(s Scenario) (AuditReport, ExhaustiveReport, error) {
	linear, err := Audit(s)
	if err != nil {
		return AuditReport{}, ExhaustiveReport{}, fmt.Errorf("linear audit: %w", err)
	}
	brute, err := ExhaustiveAudit(s)
	if err != nil {
		return AuditReport{}, ExhaustiveReport{}, fmt.Errorf("exhaustive audit: %w", err)
	}
	if linear.Leak != brute.Leak {
		return linear, brute, fmt.Errorf("verdict mismatch: linear leak=%v but exhaustive leak=%v", linear.Leak, brute.Leak)
	}
	if !sameIntSet(linear.DeterminedPrivCols, brute.DeterminedPrivateCols) {
		return linear, brute, fmt.Errorf("determined-column mismatch: linear=%v exhaustive=%v",
			linear.DeterminedPrivCols, brute.DeterminedPrivateCols)
	}
	if linear.FibreSize != strconv.Itoa(brute.MinFibreSize) {
		return linear, brute, fmt.Errorf("fibre size mismatch: linear=%s exhaustive=%d", linear.FibreSize, brute.MinFibreSize)
	}
	return linear, brute, nil
}

func sameIntSet(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	seen := map[int]int{}
	for _, v := range a {
		seen[v]++
	}
	for _, v := range b {
		seen[v]--
		if seen[v] < 0 {
			return false
		}
	}
	return true
}
