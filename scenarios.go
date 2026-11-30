package fixture

// This file builds the named audit scenarios exercised by the test suite. All
// data is fictional and deterministic; no randomness or external input is
// needed to reproduce them.
//
// Column convention used in the GF(3) scenarios:
//
//	column 0     -> public mask bit (shareable)
//	columns 1, 2 -> the two private (fictional) coordinates that must stay
//	                hidden. One masked row cannot determine either private
//	                coordinate; the right pair of rows determines both.
//
// The legacy fixture.json GF(2) exercise keeps its own single-private-column
// convention via FixtureScenario.

const (
	chAudience1 = "audience1"
	chAudience2 = "audience2"
	chPartner   = "partner"
	chAuditor   = "auditor"
	chAlpha     = "alpha"
	chBeta      = "beta"
)

// gf3Mask returns the two GF(3) rows used by the parallel/cross-audience
// scenarios. Their private blocks (1,1) and (1,2) form an invertible 2x2
// matrix, while each block alone has rank 1 < 2.
func gf3Mask() [][]int {
	return [][]int{
		{1, 1, 1},
		{2, 1, 2},
	}
}

// ParallelPublicationScenario: one form version, two channels each receiving
// one masked row. Neither channel alone decides a private coordinate; the two
// rows published in parallel pin both private coordinates down.
func ParallelPublicationScenario() Scenario {
	return Scenario{
		Field:       3,
		PrivateCols: []int{1, 2},
		PublicCols:  []int{0},
		FixPublic:   []int{1},
		Versions: []Version{
			{
				ID:          "v1",
				Map:         gf3Mask(),
				Projections: map[string][]int{chAlpha: {0}, chBeta: {1}},
			},
		},
		Observations: []Observation{
			{Version: "v1", Channel: chAlpha, Index: 0},
			{Version: "v1", Channel: chBeta, Index: 1},
		},
	}
}

// CrossAudienceScenario publishes row 0 of v1 to audience1 and row 1 of the
// revised version v2 to audience2. Each projection alone keeps both private
// coordinates free; joining the strings across audiences and versions
// determines them.
func CrossAudienceScenario() Scenario {
	return Scenario{
		Field:       3,
		PrivateCols: []int{1, 2},
		PublicCols:  []int{0},
		FixPublic:   []int{2},
		Versions: []Version{
			{
				ID:          "v1",
				Map:         gf3Mask(),
				Projections: map[string][]int{chAudience1: {0}, chAudience2: {}},
			},
			{
				ID:          "v2",
				Map:         gf3Mask(),
				Projections: map[string][]int{chAudience1: {}, chAudience2: {1}},
			},
		},
		Observations: []Observation{
			{Version: "v1", Channel: chAudience1, Index: 0},
			{Version: "v2", Channel: chAudience2, Index: 1},
		},
	}
}

// RevocationScenario models a trust withdrawal. Version v1 granted the partner
// three rows, where r2 = r0 + r1 over GF(3) is a circuit whose rows all carry
// private entries. Version v2 publishes nothing to the partner anymore, but
// the old v1 strings remain retained. RetainedOnlyCurrent shows the clean
// state that results once the legacy projection is purged.
func RevocationScenario() Scenario {
	return Scenario{
		Field:       3,
		PrivateCols: []int{1, 2},
		PublicCols:  []int{0},
		FixPublic:   []int{0},
		Versions: []Version{
			{
				ID: "v1",
				Map: [][]int{
					{1, 1, 1}, // r0
					{2, 1, 2}, // r1
					{0, 2, 0}, // r2 = r0 + r1 (mod 3): 1+2=0, 1+1=2, 1+2=0
				},
				Projections: map[string][]int{chPartner: {0, 1, 2}},
			},
			{
				ID: "v2",
				Map: [][]int{
					{1, 0, 0},
					{0, 1, 1},
				},
				Projections: map[string][]int{chPartner: {}, chAuditor: {1}},
			},
		},
		Observations: []Observation{
			{Version: "v1", Channel: chPartner, Index: 0},
			{Version: "v1", Channel: chPartner, Index: 1},
			{Version: "v1", Channel: chPartner, Index: 2},
			{Version: "v2", Channel: chAuditor, Index: 1},
		},
	}
}

// RetainedOnlyCurrent strips every observation attached to revoked versions,
// i.e. what the world would look like if legacy projections were forgotten.
func RetainedOnlyCurrent(s Scenario, currentVersion string) Scenario {
	out := s
	out.Observations = make([]Observation, 0, len(s.Observations))
	for _, o := range s.Observations {
		if o.Version == currentVersion {
			out.Observations = append(out.Observations, o)
		}
	}
	return out
}

// WithObservations returns a copy of s whose retained set is replaced. It
// makes the per-channel and per-version sub-audits in the tests explicit.
func WithObservations(s Scenario, obs ...Observation) Scenario {
	out := s
	out.Observations = append([]Observation(nil), obs...)
	return out
}

// FixtureScenario adapts the legacy fixture.json input shape {field, map,
// observations:[row indices]} to a Scenario. The map's last column is treated
// as the private coordinate and all rows share a single "default" channel.
func FixtureScenario(field int, encMap [][]int, rowIndices []int) Scenario {
	rows := make([]int, len(encMap))
	for i := range encMap {
		rows[i] = i
	}
	obs := make([]Observation, len(rowIndices))
	for i, r := range rowIndices {
		obs[i] = Observation{Version: "v1", Channel: "default", Index: r}
	}
	width := len(encMap[0])
	pub := make([]int, width-1)
	for i := range pub {
		pub[i] = i
	}
	return Scenario{
		Field:       field,
		PrivateCols: []int{width - 1},
		PublicCols:  pub,
		Versions: []Version{
			{ID: "v1", Map: encMap, Projections: map[string][]int{"default": rows}},
		},
		Observations: obs,
	}
}
