package fixture

import (
	"fmt"
)

// Observation selects one published component: row Index of the version's
// linear map, released on Channel (the audience/view) named by the policy.
type Observation struct {
	Version string `json:"version"`
	Channel string `json:"channel"`
	Index   int    `json:"index"`
}

// Version is one form revision. Map is the linear encoding y = Map*x over the
// scenario field. Projections list, per channel, the map rows that channel's
// audience is allowed to see.
type Version struct {
	ID          string           `json:"id"`
	Map         [][]int          `json:"map"`
	Projections map[string][]int `json:"projections"`
}

// Scenario is a full audit input. The form vector x is split into private
// coordinates (the fictional bits that must stay hidden) and public
// coordinates (shareable bits); FixPublic is only consumed by the exhaustive
// fibre enumerator, the linear audit itself is independent of fixed values.
type Scenario struct {
	Field        int           `json:"field"`
	PrivateCols  []int         `json:"private_cols"`
	PublicCols   []int         `json:"public_cols"`
	FixPublic    []int         `json:"fix_public"`
	Versions     []Version     `json:"versions"`
	Observations []Observation `json:"observations"`
}

// scenarioField builds and validates the field once.
func (s Scenario) scenarioField() (Field, error) {
	return NewField(s.Field)
}

// Validate checks shape, column partition, projection indices and observation
// references. The private and public columns together must partition every
// map column exactly once.
func (s Scenario) Validate() error {
	f, err := s.scenarioField()
	if err != nil {
		return err
	}
	if len(s.Versions) == 0 {
		return fmt.Errorf("scenario has no versions")
	}
	width := 0
	seenVersion := make(map[string]bool)
	matrices := make(map[string]Matrix)
	for vi := range s.Versions {
		v := &s.Versions[vi]
		if v.ID == "" {
			return fmt.Errorf("version %d has no id", vi)
		}
		if seenVersion[v.ID] {
			return fmt.Errorf("duplicate version id %q", v.ID)
		}
		seenVersion[v.ID] = true
		m, err := NewMatrix(f, v.Map)
		if err != nil {
			return fmt.Errorf("version %q: %w", v.ID, err)
		}
		matrices[v.ID] = m
		if vi == 0 {
			width = m.ColsCount()
		} else if m.ColsCount() != width {
			return fmt.Errorf("version %q has %d columns, want %d", v.ID, m.ColsCount(), width)
		}
		for ch, rows := range v.Projections {
			for _, r := range rows {
				if r < 0 || r >= m.RowsCount() {
					return fmt.Errorf("version %q channel %q references row %d outside [0,%d)", v.ID, ch, r, m.RowsCount())
				}
			}
		}
	}
	// Column partition.
	if len(s.PrivateCols)+len(s.PublicCols) != width {
		return fmt.Errorf("private (%d) + public (%d) columns must cover all %d columns",
			len(s.PrivateCols), len(s.PublicCols), width)
	}
	seen := make([]bool, width)
	for _, c := range append(append([]int(nil), s.PrivateCols...), s.PublicCols...) {
		if c < 0 || c >= width {
			return fmt.Errorf("column index %d outside [0,%d)", c, width)
		}
		if seen[c] {
			return fmt.Errorf("column %d appears more than once in the partition", c)
		}
		seen[c] = true
	}
	if len(s.FixPublic) != 0 && len(s.FixPublic) != len(s.PublicCols) {
		return fmt.Errorf("fix_public has %d values for %d public columns", len(s.FixPublic), len(s.PublicCols))
	}
	for _, v := range s.FixPublic {
		if v < 0 || v >= f.P {
			return fmt.Errorf("fixed public value %d outside GF(%d)", v, f.P)
		}
	}
	// Observations reference existing version/channel/row triples and are not
	// duplicated (the same published row counted twice is not a new constraint).
	seenObs := make(map[Observation]bool)
	for i, o := range s.Observations {
		m, ok := matrices[o.Version]
		if !ok {
			return fmt.Errorf("observation %d references unknown version %q", i, o.Version)
		}
		rows, ok := s.version(o.Version).Projections[o.Channel]
		if !ok {
			return fmt.Errorf("observation %d references unknown channel %q on version %q", i, o.Channel, o.Version)
		}
		if !containsInt(rows, o.Index) {
			return fmt.Errorf("observation %d: row %d is not published on channel %q of version %q", i, o.Index, o.Channel, o.Version)
		}
		if o.Index < 0 || o.Index >= m.RowsCount() {
			return fmt.Errorf("observation %d row index %d out of range", i, o.Index)
		}
		if seenObs[o] {
			return fmt.Errorf("observation %d duplicates %v", i, o)
		}
		seenObs[o] = true
	}
	return nil
}

func (s Scenario) version(id string) *Version {
	for i := range s.Versions {
		if s.Versions[i].ID == id {
			return &s.Versions[i]
		}
	}
	return nil
}

func containsInt(vals []int, want int) bool {
	for _, v := range vals {
		if v == want {
			return true
		}
	}
	return false
}

// jointRows materializes the stacked linear system B behind the currently
// retained observations, returning B and the observation attached to each
// B row.
func (s Scenario) jointRows() (Matrix, []Observation, error) {
	f, err := s.scenarioField()
	if err != nil {
		return Matrix{}, nil, err
	}
	var rows [][]int
	var attached []Observation
	for _, o := range s.Observations {
		m, err := NewMatrix(f, s.version(o.Version).Map)
		if err != nil {
			return Matrix{}, nil, err
		}
		rows = append(rows, m.Row(o.Index))
		attached = append(attached, o)
	}
	joint, err := NewMatrix(f, rows)
	if err != nil {
		return Matrix{}, nil, err
	}
	return joint, attached, nil
}
