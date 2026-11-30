package fixture

import (
	"encoding/json"
	"fmt"
	"os"
)

// ScenarioFile is the on-disk JSON envelope for one audit run.
type ScenarioFile struct {
	Title    string   `json:"title,omitempty"`
	Scenario Scenario `json:"scenario"`
}

// AuditFile is the JSON envelope emitted by cmd/audit and consumed by
// cmd/verify and scripts/verify_cert.py.
type AuditFile struct {
	Title         string                `json:"title,omitempty"`
	Scenario      Scenario              `json:"scenario"`
	Report        AuditReport           `json:"report"`
	Exhaustive    *ExhaustiveReport     `json:"exhaustive,omitempty"`
	RelationCerts []RelationCertificate `json:"relation_certificates"`
	RankCerts     []RankCertificate     `json:"rank_certificates"`
}

// LoadScenarioFile reads a full ScenarioFile or, for backward compatibility
// with the shipped fixture.json, a single {"field","map","observations"}
// object / the fixture envelope wrapping such objects in "cases".
func LoadScenarioFile(path string) ([]ScenarioFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var full ScenarioFile
	if err := json.Unmarshal(data, &full); err == nil && full.Scenario.Field != 0 {
		if err := full.Scenario.Validate(); err != nil {
			return nil, err
		}
		return []ScenarioFile{full}, nil
	}
	// Legacy single-object shape.
	var legacy struct {
		Field        int     `json:"field"`
		Map          [][]int `json:"map"`
		Observations []int   `json:"observations"`
	}
	if err := json.Unmarshal(data, &legacy); err == nil && legacy.Field != 0 {
		return []ScenarioFile{{Scenario: FixtureScenario(legacy.Field, legacy.Map, legacy.Observations)}}, nil
	}
	// Legacy multi-case envelope used by fixture.json.
	var fixture struct {
		Title string `json:"title"`
		Cases []struct {
			ID    string `json:"id"`
			Input struct {
				Field        int     `json:"field"`
				Map          [][]int `json:"map"`
				Observations []int   `json:"observations"`
			} `json:"input"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		return nil, fmt.Errorf("unrecognised scenario file %q: %w", path, err)
	}
	if len(fixture.Cases) == 0 {
		return nil, fmt.Errorf("scenario file %q contains no cases", path)
	}
	out := make([]ScenarioFile, 0, len(fixture.Cases))
	for _, tc := range fixture.Cases {
		s := FixtureScenario(tc.Input.Field, tc.Input.Map, tc.Input.Observations)
		out = append(out, ScenarioFile{Title: fixture.Title + "/" + tc.ID, Scenario: s})
	}
	return out, nil
}

// BuildAuditFile runs the linear audit and, when the private space is small
// enough to enumerate cheaply, attaches the brute-force cross-check.
func BuildAuditFile(title string, s Scenario, withExhaustive bool) (AuditFile, error) {
	report, err := Audit(s)
	if err != nil {
		return AuditFile{}, err
	}
	out := AuditFile{
		Title:         title,
		Scenario:      s,
		Report:        report,
		RelationCerts: report.RelationCertificates,
		RankCerts:     report.RankCertificates,
	}
	if withExhaustive && enumerationBudget(s) {
		brute, err := ExhaustiveAudit(s)
		if err != nil {
			return AuditFile{}, err
		}
		out.Exhaustive = &brute
	}
	return out, nil
}

// enumerationBudget keeps brute force on genuinely small forms: at most 5^7
// private assignments and a small joint matrix.
func enumerationBudget(s Scenario) bool {
	k := len(s.PrivateCols)
	if k > 7 {
		return false
	}
	est := 1
	for i := 0; i < k; i++ {
		est *= s.Field
	}
	return est <= 80_000
}

// WriteJSON writes v as indented JSON with a trailing newline.
func WriteJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if path == "" || path == "-" {
		_, err := os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
